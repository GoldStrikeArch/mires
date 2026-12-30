use std::rc::Rc;

use super::step_map::{Deletion, MapResult, StepMap};

/// A pipeline of step maps. A mirror records that one map undoes another: a position deleted by the
/// first is then recovered at the second. A slice shares the maps with the mapping it was taken from,
/// until one of them changes.
#[derive(Clone, Default)]
pub struct Mapping {
    maps: Rc<Vec<StepMap>>,
    mirrors: Option<Rc<Vec<(usize, usize)>>>,
    from: usize,
    to: usize,
}

impl Mapping {
    pub fn maps(&self) -> &[StepMap] {
        &self.maps
    }

    /// The part of the mapping from a map on.
    pub fn slice(&self, from: usize) -> Mapping {
        Mapping {
            maps: self.maps.clone(),
            mirrors: self.mirrors.clone(),
            from,
            to: self.maps.len(),
        }
    }

    pub fn append_map(&mut self, map: StepMap, mirror: Option<usize>) {
        let maps = Rc::make_mut(&mut self.maps);
        maps.push(map);
        self.to = maps.len();
        if let Some(mirror) = mirror {
            self.set_mirror(self.to - 1, mirror);
        }
    }

    fn mirror(&self, index: usize) -> Option<usize> {
        self.mirrors.as_ref()?.iter().find_map(|&(a, b)| {
            if a == index {
                Some(b)
            } else {
                (b == index).then_some(a)
            }
        })
    }

    pub fn set_mirror(&mut self, index: usize, mirror: usize) {
        let mirrors = self.mirrors.get_or_insert_with(Rc::default);
        Rc::make_mut(mirrors).push((index, mirror));
    }

    fn append_mapping_inverted(&mut self, mapping: &Mapping) {
        let total = self.maps.len() + (mapping.to - mapping.from);
        for index in (mapping.from..mapping.to).rev() {
            let mirror = mapping
                .mirror(index)
                .filter(|&mirror| mirror > index && mirror < mapping.to)
                .map(|mirror| total - (mirror - mapping.from) - 1);
            self.append_map(mapping.maps[index].invert(), mirror);
        }
    }

    pub fn invert(&self) -> Mapping {
        let mut inverse = Mapping::default();
        inverse.append_mapping_inverted(self);
        inverse
    }

    pub fn map(&self, pos: usize, assoc: i32) -> usize {
        if self.mirrors.is_some() {
            return self.map_result(pos, assoc).pos;
        }
        let maps = &self.maps[self.from..self.to];
        maps.iter().fold(pos, |pos, map| map.map(pos, assoc))
    }

    pub fn map_result(&self, mut pos: usize, assoc: i32) -> MapResult {
        let mut deletion = Deletion::default();
        let mut index = self.from;
        while index < self.to {
            let result = self.maps[index].map_result(pos, assoc);
            let mirror = result.recover.and_then(|recovery| {
                let mirror = self.mirror(index)?;
                (mirror > index && mirror < self.to).then_some((mirror, recovery))
            });
            if let Some((mirror, recovery)) = mirror {
                pos = self.maps[mirror].recover(recovery);
                index = mirror + 1;
                continue;
            }
            deletion = deletion.union(result.deletion);
            pos = result.pos;
            index += 1;
        }
        MapResult {
            pos,
            deletion,
            recover: None,
        }
    }
}
