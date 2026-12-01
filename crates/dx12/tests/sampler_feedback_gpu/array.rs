//! Precompiled-DXIL sampler-feedback writes to one layer of a 2D array.
//!
//! Both opaque feedback modes decode the untouched layer and the written
//! layer. Dropping the bind group and ordinary binding handles before decode
//! confirms the recorded compute command retains what native execution needs.

use super::*;

const DXIL_MIN_MIP: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/assets/sampler_feedback/min_mip_array.dxil"
));
const DXIL_MIP_REGION: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/assets/sampler_feedback/mip_region_array.dxil"
));

fn array_texture(device: &Device<Dx12>) -> Texture<Dx12> {
    device
        .create_texture(&TextureDesc {
            label: Some("sampler-feedback array source".into()),
            dimension: TextureDimension::D2,
            extent: [32, 32, 1],
            array_layers: 2,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 3,
            samples: 1,
            usage: TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        })
        .expect("create sampler-feedback array source")
}

fn entry(binding: u32, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        ty,
        visibility: vec![ShaderStage::Compute],
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    }
}

fn shader_bytes(mode: SamplerFeedbackMode) -> &'static [u8] {
    match mode {
        SamplerFeedbackMode::MinMip => DXIL_MIN_MIP,
        SamplerFeedbackMode::MipRegionUsed => DXIL_MIP_REGION,
    }
}

#[test]
fn sampler_feedback_dxil_2d_array_writes_only_selected_layer_in_both_modes() {
    let device =
        block(Dx12Instance::new().expect("DX12 instance").open_default()).expect("DX12 device");
    let Some(domain) = device.sampler_feedback() else {
        eprintln!("SKIP: DX12 sampler feedback unsupported");
        return;
    };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id;
    for (ordinal, mode, cleared, written) in [
        (81_201, SamplerFeedbackMode::MinMip, 255u8, 0u8),
        (81_202, SamplerFeedbackMode::MipRegionUsed, 0u8, 255u8),
    ] {
        let sampled = array_texture(&device);
        let map = domain
            .create_map(
                &sampled,
                SamplerFeedbackDesc {
                    mode,
                    mip_region: [4, 4],
                },
            )
            .expect("create sampler-feedback array map");
        assert_eq!(map.binding_dimension(), TextureViewDimension::D2Array);
        let view = device
            .create_view(
                &sampled,
                &TextureViewDesc {
                    format: TextureFormat::Rgba8Unorm,
                    dimension: TextureViewDimension::D2Array,
                    aspects: TextureAspects::COLOR,
                    mips: 0..3,
                    layers: 0..2,
                },
            )
            .expect("create array source view");
        let sampler = device
            .create_sampler(&SamplerDesc {
                label: Some("sampler-feedback array sampler".into()),
                address: [AddressMode::ClampToEdge; 3],
                mag_filter: FilterMode::Nearest,
                min_filter: FilterMode::Nearest,
                mip_filter: FilterMode::Nearest,
                lod: 0.0..3.0,
                anisotropy: 1,
                compare: None,
                border: None,
            })
            .expect("create sampler-feedback array sampler");
        let layout = device
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: Some("sampler-feedback array layout".into()),
                entries: vec![
                    entry(
                        0,
                        BindingType::SampledTexture {
                            sample: TextureSampleType::Float,
                            dimension: TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                    ),
                    entry(
                        1,
                        BindingType::Sampler {
                            filtering: false,
                            comparison: false,
                        },
                    ),
                    entry(
                        2,
                        BindingType::SamplerFeedback {
                            mode,
                            dimension: TextureViewDimension::D2Array,
                        },
                    ),
                ],
            })
            .expect("create sampler-feedback array layout");
        let group = device
            .create_bind_group(&BindGroupDesc {
                label: Some("sampler-feedback array group"),
                layout: &layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&view),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(&sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        // SAFETY: the DXIL asset uses this paired array SRV,
                        // sampler and mode-matching feedback UAV only.
                        resource: BindingResource::SamplerFeedback(unsafe { map.binding() }),
                    },
                ],
            })
            .expect("create sampler-feedback array group");
        let shader = block(device.shader(ShaderDesc {
            label: Some("sampler-feedback array DXIL".into()),
            format: ShaderFormat::Dxil,
            bytes: Arc::from(shader_bytes(mode)),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: None,
            }],
            required_features: vec![SHADER_FEATURE_SAMPLER_FEEDBACK.into()],
        }))
        .expect("admit sampler-feedback array DXIL");
        let pipeline_layout = device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: Some("sampler-feedback array pipeline layout"),
                groups: &[&layout],
                push_constants: &[],
            })
            .expect("create sampler-feedback array pipeline layout");
        let compute = device.compute().expect("DX12 compute domain");
        let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
            label: Some("sampler-feedback array compute".into()),
            layout: pipeline_layout,
            compute: PipelineStage {
                module: shader,
                entry: "main".into(),
                constants: vec![],
            },
            required_subgroup_size: None,
            cache: None,
        }))
        .expect("create sampler-feedback array pipeline");
        let mut encoder = device.encoder(lane).expect("feedback array encoder");
        encoder
            .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &sampled,
                    mips: 0..3,
                    layers: 0..2,
                    aspects: TextureAspects::COLOR,
                },
                ownership: None,
                layout: Some((ImageLayout::Common, ImageLayout::ShaderReadOnly)),
                usage: StateTransition {
                    from: TextureUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: TextureUses {
                        stages: StageMask::COMPUTE,
                        accesses: AccessMask::SHADER_READ,
                    },
                },
            })])
            .expect("array source to shader read");
        domain
            .clear(&mut encoder, &map)
            .expect("clear feedback map");
        domain
            .transition(
                &mut encoder,
                &map,
                SamplerFeedbackState::UnorderedAccess,
                SamplerFeedbackState::UnorderedAccess,
            )
            .expect("feedback UAV ordering");
        {
            let mut pass = compute.begin(&mut encoder).expect("begin feedback compute");
            pass.set_pipeline(&pipeline)
                .expect("bind feedback pipeline");
            pass.set_bind_group(0, &group, &[])
                .expect("bind feedback array group");
            pass.dispatch([1, 1, 1]).expect("write layer-one feedback");
            pass.finish().expect("finish feedback compute");
        }
        // The native recorded command owns all descriptors and their paired
        // resources. Decode retains the opaque map independently below.
        drop(group);
        drop(view);
        drop(sampler);
        assert_eq!(map.decode_layout().array_layers, 2);
        let bytes = decode_readback(&device, &domain, lane, &map, encoder, ordinal);
        assert_eq!(bytes[0], cleared, "mode={mode:?}, untouched layer start");
        assert_eq!(
            bytes[DECODE_LAYER_BYTES as usize], written,
            "mode={mode:?}, written layer start"
        );
        assert_eq!(
            bytes[DECODE_LAYER_BYTES as usize + 7 * DECODE_ROW_BYTES as usize + 7],
            cleared,
            "mode={mode:?}, written layer far corner remains clear"
        );
        println!(
            "DXIL 2DArray sampler feedback {mode:?}: layer0={}, layer1={}, far={}",
            bytes[0],
            bytes[DECODE_LAYER_BYTES as usize],
            bytes[DECODE_LAYER_BYTES as usize + 7 * DECODE_ROW_BYTES as usize + 7]
        );
    }
}
