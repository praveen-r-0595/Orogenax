use std::collections::HashSet;

use egui_snarl::NodeId;

use super::node::TerrainNode;
use super::{upstream_in_snarl, GraphDoc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticSeverity {
    Warning,
    Error,
}

#[derive(Clone, Debug)]
pub struct NodeDiagnostic {
    pub sheet: usize,
    pub node: NodeId,
    pub severity: DiagnosticSeverity,
    pub code: &'static str,
    pub message: String,
}

pub fn is_standard_engine_res(res: u32) -> bool {
    if res >= 256 && res <= 16_384 && res.is_power_of_two() {
        return true;
    }
    matches!(
        res,
        505 | 1009 | 2017 | 4033 | 8129 | 513 | 1025 | 2049 | 4097
    )
}

pub fn validate_graph(
    doc: &GraphDoc,
    non_finite_nodes: &HashSet<(usize, NodeId)>,
    normalize_splatmap: bool,
) -> Vec<NodeDiagnostic> {
    let mut diags = Vec::new();
    let portal_outs: HashSet<String> = doc
        .all_portal_out_names()
        .into_iter()
        .map(|(name, _)| name)
        .collect();

    for sheet in 0..doc.sheet_count() {
        let Some(snarl) = doc.snarl_at(sheet) else {
            continue;
        };
        for (node_id, node) in snarl.node_ids() {
            // 1. Missing required input
            for (in_idx, spec) in node.input_specs().iter().enumerate() {
                if !spec.optional && upstream_in_snarl(snarl, node_id, in_idx).is_none() {
                    diags.push(NodeDiagnostic {
                        sheet,
                        node: node_id,
                        severity: DiagnosticSeverity::Error,
                        code: "MISSING_INPUT",
                        message: format!("Missing required input '{}'", spec.name),
                    });
                }
            }

            // 2. Unlinked PortalIn
            if let TerrainNode::PortalIn { name, .. } = node {
                if !portal_outs.contains(name) {
                    diags.push(NodeDiagnostic {
                        sheet,
                        node: node_id,
                        severity: DiagnosticSeverity::Warning,
                        code: "UNLINKED_PORTAL",
                        message: format!("No matching PortalOut named '{name}'"),
                    });
                }
            }

            // 3. NaN/Inf runtime output check
            if non_finite_nodes.contains(&(sheet, node_id)) {
                diags.push(NodeDiagnostic {
                    sheet,
                    node: node_id,
                    severity: DiagnosticSeverity::Error,
                    code: "NON_FINITE",
                    message: "Output contained NaN/Inf values".to_string(),
                });
            }

            // 4. FileInput RAW resolution mismatch
            if let TerrainNode::FileInput { path, r16_size, .. } = node {
                let lower = path.to_lowercase();
                if (lower.ends_with(".r16") || lower.ends_with(".raw")) && *r16_size != doc.build_res
                {
                    diags.push(NodeDiagnostic {
                        sheet,
                        node: node_id,
                        severity: DiagnosticSeverity::Warning,
                        code: "RESOLUTION_MISMATCH",
                        message: format!(
                            "RAW size ({r16_size}px) differs from Build resolution ({}px)",
                            doc.build_res
                        ),
                    });
                }
            }

            // 5. Output-specific checks
            if matches!(node, TerrainNode::Output) {
                let splat_count = (2..=5)
                    .filter(|&i| upstream_in_snarl(snarl, node_id, i).is_some())
                    .count();
                if splat_count >= 2 && !normalize_splatmap {
                    diags.push(NodeDiagnostic {
                        sheet,
                        node: node_id,
                        severity: DiagnosticSeverity::Warning,
                        code: "SPLAT_UNNORMALIZED",
                        message: "Multiple splat masks connected with Splatmap Normalization disabled".to_string(),
                    });
                }
                if !is_standard_engine_res(doc.build_res) {
                    diags.push(NodeDiagnostic {
                        sheet,
                        node: node_id,
                        severity: DiagnosticSeverity::Warning,
                        code: "UNSUPPORTED_EXPORT_RES",
                        message: format!(
                            "Build resolution {} is non-standard for UE5/Unity/POT pipelines",
                            doc.build_res
                        ),
                    });
                }
                if doc.world_bounds.size_xz_m.x <= 0.0 || doc.world_bounds.size_xz_m.y <= 0.0 {
                    diags.push(NodeDiagnostic {
                        sheet,
                        node: node_id,
                        severity: DiagnosticSeverity::Error,
                        code: "INVALID_WORLD_BOUNDS",
                        message: "WorldBounds size_xz_m must be positive".to_string(),
                    });
                }
            }
        }
    }

    diags
}
