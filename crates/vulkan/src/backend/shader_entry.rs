//! Entry point admission from the parsed WGSL module or native SPIR-V.

use super::{Error, Result, VulkanShader, api};

impl VulkanShader {
    pub(in crate::backend) fn validate_entry(
        &self,
        name: &str,
        stage: api::ShaderStage,
    ) -> Result<()> {
        let present = match &self.0.wgsl {
            Some(source) => source.has_entry(name, stage)?,
            None => spirv_entry_id(&self.0.words, name, stage).is_some(),
        };
        if !present {
            return Err(Error::Shader(format!(
                "missing Vulkan {stage:?} shader entry {name}"
            )));
        }
        Ok(())
    }
}

pub(in crate::backend) fn spirv_entry_id(
    words: &[u32],
    name: &str,
    stage: api::ShaderStage,
) -> Option<u32> {
    let model = match stage {
        api::ShaderStage::Vertex => 0,
        api::ShaderStage::Fragment => 4,
        api::ShaderStage::Compute => 5,
        api::ShaderStage::Task => 5364,
        api::ShaderStage::Mesh => 5365,
        _ => return None,
    };
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut offset = 5usize;
    let mut selected = None;
    while let Some(&header) = words.get(offset) {
        let opcode = header & 0xffff;
        let count = (header >> 16) as usize;
        if count == 0 {
            return None;
        }
        let instruction = words.get(offset..offset.checked_add(count)?)?;
        if opcode == 54 {
            // OpFunction follows all entry-point declarations.
            break;
        }
        if let [_, execution, id, encoded @ ..] = instruction {
            if opcode == 15
                && *execution == model
                && encoded
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .take_while(|byte| *byte != 0)
                    .eq(name.bytes())
                && selected.replace(*id).is_some()
            {
                return None;
            }
        }
        offset += count;
    }
    selected
}
