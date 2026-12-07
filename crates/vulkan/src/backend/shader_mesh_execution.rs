//! Selected mesh and task SPIR-V execution modes used by pipeline admission.

use fluxel_rhi_core::api::ShaderStage;

#[derive(Default)]
pub(crate) struct MeshExecutionModes {
    pub topology: Option<u32>,
    pub local_size: Option<[u32; 3]>,
    pub output_vertices: Option<u32>,
    pub output_primitives: Option<u32>,
}

pub(crate) fn mesh_execution_modes(
    words: &[u32],
    entry: &str,
    stage: ShaderStage,
) -> Option<MeshExecutionModes> {
    let model = match stage {
        ShaderStage::Task => 5364, // TaskEXT
        ShaderStage::Mesh => 5365, // MeshEXT
        _ => return None,
    };
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut selected = None;
    let mut offset = 5;
    while offset < words.len() {
        let header = words[offset];
        let count = (header >> 16) as usize;
        if count == 0 {
            return None;
        }
        let instruction = words.get(offset..offset.checked_add(count)?)?;
        if let [_, execution, id, name @ ..] = instruction {
            // OpEntryPoint's literal string ends before the interface IDs.
            if header & 0xffff == 15
                && *execution == model
                && name
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .take_while(|byte| *byte != 0)
                    .eq(entry.bytes())
                && selected.replace(*id).is_some()
            {
                return None;
            }
        }
        offset += count;
    }
    let id = selected?;
    let mut modes = MeshExecutionModes::default();
    offset = 5;
    while offset < words.len() {
        let header = words[offset];
        let count = (header >> 16) as usize;
        let instruction = &words[offset..offset + count];
        // OpExecutionModeId and WorkgroupSize specialization remain native
        // driver inputs. Only literal declarations can be checked here.
        if header & 0xffff == 16 && instruction.get(1) == Some(&id) {
            let duplicate = match instruction.get(2..)? {
                [17, x, y, z] => modes.local_size.replace([*x, *y, *z]).is_some(),
                [26, vertices] => modes.output_vertices.replace(*vertices).is_some(),
                [5270, primitives] => modes.output_primitives.replace(*primitives).is_some(),
                [mode @ (27 | 5269 | 5298)] => modes.topology.replace(*mode).is_some(),
                _ => false,
            };
            if duplicate {
                return None;
            }
        }
        offset += count;
    }
    Some(modes)
}
