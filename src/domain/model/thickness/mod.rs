use crate::{
    domain::{
        Blocks, Model,
        block::{Elements, thickness::ThicknessItems},
    },
    math::Quantity,
    units::Length,
};

/// Elements that are extruded by a thickness, which are numbered through all of the blocks that
/// hold them, one block after another.
pub trait ThicknessElements
where
    Self: Elements,
{
    /// The number of elements.
    fn number_of_elements(&self) -> usize;
    /// The thickness of an element, or none if there is no such element.
    fn thickness_of_element(&self, element: usize) -> Option<Quantity<Length>>;
}

impl<B> ThicknessElements for B
where
    B: ThicknessItems,
{
    fn number_of_elements(&self) -> usize {
        self.number_of_items()
    }
    fn thickness_of_element(&self, element: usize) -> Option<Quantity<Length>> {
        (element < self.number_of_items()).then(|| self.thickness_of(element))
    }
}

impl<B1, B2> ThicknessElements for Blocks<B1, B2>
where
    B1: ThicknessElements,
    B2: ThicknessElements,
{
    fn number_of_elements(&self) -> usize {
        self.0.number_of_elements() + self.1.number_of_elements()
    }
    fn thickness_of_element(&self, element: usize) -> Option<Quantity<Length>> {
        match element.checked_sub(self.0.number_of_elements()) {
            None => self.0.thickness_of_element(element),
            Some(element) => self.1.thickness_of_element(element),
        }
    }
}

impl<B, const D: usize> ThicknessElements for Model<B, D>
where
    B: ThicknessElements,
{
    fn number_of_elements(&self) -> usize {
        self.blocks.number_of_elements()
    }
    fn thickness_of_element(&self, element: usize) -> Option<Quantity<Length>> {
        self.blocks.thickness_of_element(element)
    }
}
