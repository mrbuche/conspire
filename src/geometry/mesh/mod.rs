#[cfg(test)]
pub mod test;

mod base;
mod buffer;
mod connectivity;
mod decomposition;
pub(crate) mod differential;
mod error;
mod fit;
mod from;
mod into;
mod patch;
mod quality;
mod read;
mod remesh;
pub(crate) mod retain;
mod sampling;
mod sets;
mod sheets;
mod simplex;
mod smooth;
mod tessellation;
mod write;

pub use from::Dualization;
pub use sets::{NodeSet, NodeSets, SideSet, SideSets};

pub use self::{
    connectivity::{
        Connectivities, Connectivity, polytopal::PolytopalConnectivity,
        primitive::PrimitiveConnectivity,
    },
    decomposition::{Bisection, Decomposition, DecompositionQuality},
    differential::{laplace::Weighting, sizing::Tolerance},
    error::MeshError,
    fit::Fitting,
    patch::Patch,
    quality::{
        metrics::Verdict,
        topology::{
            FlipReport, Improvement, ImprovementReport, InsertionReport, InvalidTetrahedra,
            RepairReport, SliverReport,
        },
    },
    read::Input,
    remesh::{AnisotropicSizing, IsotropicSizing, Remeshing, RemeshingMetric},
    simplex::{ShapeGradient, Simplex, Simplices, SimplicialElements},
    smooth::Smoothing,
    tessellation::{
        Tessellation,
        corefine::{Constraint, Corefined, Crossing, Interfaces, Polyline, Region, Side},
        cut::Class,
        manifold::Manifold,
        watertight::{Defects, Watertight},
        write::Stl,
    },
    write::{Output, exodus::ExodusFormat, vtk::Vtk},
};

use crate::{
    geometry::Coordinates,
    math::{Incidence, Labels},
};
use std::sync::OnceLock;

pub struct Mesh<const D: usize> {
    connectivities: Connectivities,
    coordinates: Coordinates<D>,
    node_labels: Option<Labels>,
    node_sets: NodeSets,
    side_sets: SideSets,
    nodes_elements: OnceLock<Incidence>,
    nodes_nodes: OnceLock<Incidence>,
}
