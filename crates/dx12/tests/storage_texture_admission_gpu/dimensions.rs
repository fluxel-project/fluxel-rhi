//! Typed storage load, store, and read-modify-write on real line and volume UAVs.

use super::*;

#[path = "../support/single_submission.rs"]
mod single_submission;

use single_submission::submit;

#[test]
fn d1_typed_uav_accesses_execute_on_the_selected_texel() {
    for language in [ShaderFormat::Hlsl(60), ShaderFormat::Wgsl] {
        check_accesses(
            TextureDimension::D1,
            TextureViewDimension::D1,
            [2, 1, 1],
            language,
        );
    }
}

#[test]
fn d3_typed_uav_accesses_execute_on_the_selected_voxel() {
    for language in [ShaderFormat::Hlsl(60), ShaderFormat::Wgsl] {
        check_accesses(
            TextureDimension::D3,
            TextureViewDimension::D3,
            [2, 2, 2],
            language,
        );
    }
}

fn check_accesses(
    dimension: TextureDimension,
    view_dimension: TextureViewDimension,
    extent: [u32; 3],
    language: ShaderFormat,
) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let accesses = [
        StorageAccess::Read,
        StorageAccess::ReadWrite,
        StorageAccess::Write,
    ];
    let format = TextureFormat::R32Uint;
    for access in accesses {
        device
            .storage_texture_binding_support(
                format,
                view_dimension,
                access,
                &[ShaderStage::Compute],
            )
            .unwrap();
    }
    let desc = TextureDesc {
        label: None,
        dimension,
        extent,
        array_layers: 1,
        format,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::STORAGE_BINDING | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        view_formats: vec![],
    };
    let textures = accesses.map(|_| device.create_texture(&desc).unwrap());
    let view = view_desc(format, view_dimension, 0..1);
    let views = textures.each_ref().map(|texture| {
        device
            .texture_view_usage_support(texture, &view, TextureUsage::STORAGE_BINDING)
            .unwrap();
        device
            .create_texture_view_with_usage(texture, &view, TextureUsage::STORAGE_BINDING)
            .unwrap()
    });
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: accesses
                .into_iter()
                .enumerate()
                .map(|(binding, access)| BindGroupLayoutEntry {
                    binding: binding as u32,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::StorageTexture {
                        format,
                        dimension: view_dimension,
                        access,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                })
                .collect(),
        })
        .unwrap();
    let entries: Vec<_> = views
        .iter()
        .enumerate()
        .map(|(binding, view)| BindGroupEntry {
            binding: binding as u32,
            resource: BindingResource::TextureView(view),
        })
        .collect();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &entries,
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();

    let source = shader_source(dimension, language);
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: language,
        bytes: Arc::from(source.into_bytes()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let compute = device.compute().unwrap();
    let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
        label: None,
        layout: pipeline_layout,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        cache: None,
        required_subgroup_size: None,
    }))
    .unwrap();

    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut encoder = device.encoder(lane).unwrap();
    let texel_count: u32 = extent.iter().product();
    for (texture, seed) in textures.iter().zip([0x1200_u32, 0x3400_u32]) {
        let bytes: Vec<_> = (0..texel_count)
            .flat_map(|i| (seed + i).to_le_bytes())
            .collect();
        encoder
            .write_texture(
                TextureRegion {
                    texture,
                    mip: 0,
                    origin: [0; 3],
                    extent,
                    aspect: TextureAspects::COLOR,
                },
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: extent[0] * 4,
                    rows_per_image: extent[1],
                },
                &bytes,
            )
            .unwrap();
    }
    let storage = [
        AccessMask::SHADER_READ,
        AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
        AccessMask::SHADER_WRITE,
    ]
    .map(|accesses| TextureUses {
        stages: StageMask::COMPUTE,
        accesses,
    });
    let transfers = std::array::from_fn::<_, 3, _>(|i| {
        texture_barrier(
            &textures[i],
            TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            storage[i],
            ImageLayout::Common,
            ImageLayout::General,
        )
    });
    encoder.transition_resources(&transfers).unwrap();
    let mut pass = compute.begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();

    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 1536,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let origin = extent.map(|extent| extent - 1);
    let tickets = std::array::from_fn::<_, 3, _>(|i| {
        let texture = &textures[i];
        let offset = i as u64 * 512;
        encoder
            .transition_resources(&[texture_barrier(
                texture,
                storage[i],
                TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
                ImageLayout::General,
                ImageLayout::CopySrc,
            )])
            .unwrap();
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture,
                    mip: 0,
                    origin,
                    extent: [1, 1, 1],
                    aspect: TextureAspects::COLOR,
                },
                &readback,
                TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: 256,
                    rows_per_image: 1,
                },
            )
            .unwrap();
        encoder
            .readback_buffer(&readback, offset..offset + 4)
            .unwrap()
    });
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    let input = 0x1200 + texel_count - 1;
    let expected = [input, input + 0x3400 + texel_count - 1, input ^ 0xdeadbeef];
    for ((ticket, expected), access) in tickets.into_iter().zip(expected).zip(accesses) {
        // SAFETY: this checkpoint covers every copy and each ticket selects one initialized texel.
        let actual = unsafe { block(device.read_after(ticket, &point)) }.unwrap();
        assert_eq!(
            actual.bytes,
            expected.to_le_bytes(),
            "{dimension:?} {language:?} {access:?}"
        );
    }
    println!(
        "{dimension:?} {language:?} read, read-write and write UAVs produced the exact R32Uint values"
    );
}

fn shader_source(dimension: TextureDimension, language: ShaderFormat) -> String {
    match language {
        ShaderFormat::Hlsl(_) => {
            let (suffix, coordinate) = match dimension {
                TextureDimension::D1 => ("1D", "1"),
                TextureDimension::D3 => ("3D", "uint3(1, 1, 1)"),
                _ => unreachable!("the fixture uses a line or volume"),
            };
            format!(
                "RWTexture{suffix}<uint> input : register(u0);
                 RWTexture{suffix}<uint> updated : register(u1);
                 RWTexture{suffix}<uint> output : register(u2);
                 [numthreads(1, 1, 1)] void main() {{
                     uint value = input[{coordinate}];
                     updated[{coordinate}] = updated[{coordinate}] + value;
                     output[{coordinate}] = value ^ 0xdeadbeef;
                 }}"
            )
        }
        ShaderFormat::Wgsl => {
            let (suffix, coordinate) = match dimension {
                TextureDimension::D1 => ("1d", "1"),
                TextureDimension::D3 => ("3d", "vec3<i32>(1, 1, 1)"),
                _ => unreachable!("the fixture uses a line or volume"),
            };
            format!(
                "requires readonly_and_readwrite_storage_textures;
                 @group(0) @binding(0) var input: texture_storage_{suffix}<r32uint, read>;
                 @group(0) @binding(1) var updated: texture_storage_{suffix}<r32uint, read_write>;
                 @group(0) @binding(2) var output: texture_storage_{suffix}<r32uint, write>;
                 @compute @workgroup_size(1) fn main() {{
                     let value = textureLoad(input, {coordinate}).x;
                     let before = textureLoad(updated, {coordinate}).x;
                     textureStore(updated, {coordinate}, vec4<u32>(before + value, 0, 0, 0));
                     textureStore(output, {coordinate}, vec4<u32>(value ^ 0xdeadbeefu, 0, 0, 0));
                 }}"
            )
        }
        _ => unreachable!("the fixture tests source shader paths"),
    }
}

fn texture_barrier<'a>(
    texture: &'a Texture<Dx12>,
    from: TextureUses,
    to: TextureUses,
    old: ImageLayout,
    new: ImageLayout,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition { from, to },
        layout: Some((old, new)),
        ownership: None,
    })
}
