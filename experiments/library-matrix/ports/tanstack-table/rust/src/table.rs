//! The table: its state slices and the memoised pipeline of row models. A slice or a model is "the
//! same" when it is the same allocation.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use mires::collections::HashMap;

use crate::row_models::{
    self, ColumnFilter, ColumnSort, Columns, ColumnsById, Expanded, Pagination, RowModel,
};
use crate::value::{Column, Value};

/// How the inputs of a memoised function compare.
trait Same {
    fn same(&self, other: &Self) -> bool;
}

impl<T> Same for Rc<T> {
    fn same(&self, other: &Self) -> bool {
        Rc::ptr_eq(self, other)
    }
}

/// A string has no identity in JavaScript.
impl Same for Option<Rc<str>> {
    fn same(&self, other: &Self) -> bool {
        self.as_deref() == other.as_deref()
    }
}

impl Same for Pagination {
    fn same(&self, other: &Self) -> bool {
        self == other
    }
}

impl<A: Same, B: Same> Same for (A, B) {
    fn same(&self, other: &Self) -> bool {
        self.0.same(&other.0) && self.1.same(&other.1)
    }
}

impl<A: Same, B: Same, C: Same> Same for (A, B, C) {
    fn same(&self, other: &Self) -> bool {
        self.0.same(&other.0) && self.1.same(&other.1) && self.2.same(&other.2)
    }
}

/// The last result of a function and the inputs it came from.
struct Memo<I, R>(Option<(I, R)>);

impl<I: Same, R: Clone> Memo<I, R> {
    fn get(&self, inputs: &I) -> Option<R> {
        match &self.0 {
            Some((last, result)) if last.same(inputs) => Some(result.clone()),
            _ => None,
        }
    }

    fn store(&mut self, inputs: I, result: R) -> R {
        self.0 = Some((inputs, result.clone()));
        result
    }
}

type Model = Rc<RowModel>;

pub struct Table {
    data: Rc<Vec<Rc<Vec<Value>>>>,
    columns: Columns,
    columns_by_id: ColumnsById,

    sorting: Rc<Vec<ColumnSort>>,
    column_filters: Rc<Vec<ColumnFilter>>,
    global_filter: Option<Rc<str>>,
    grouping: Rc<Vec<String>>,
    expanded: Rc<Expanded>,
    pagination: Pagination,

    leaf_columns: Memo<Rc<Vec<String>>, Columns>,
    leaf_columns_by_id: Memo<Columns, ColumnsById>,
    core: Memo<Rc<Vec<Rc<Vec<Value>>>>, Model>,
    filtered: Memo<(Model, Rc<Vec<ColumnFilter>>, Option<Rc<str>>), Model>,
    grouped: Memo<(Rc<Vec<String>>, Model), Model>,
    sorted: Memo<(Rc<Vec<ColumnSort>>, Model), Model>,
    expanded_rows: Memo<(Rc<Expanded>, Model), Model>,
    paginated: Memo<(Model, Pagination), Model>,
}

fn by_id(columns: &[Rc<Column>]) -> ColumnsById {
    let mut by_id = HashMap::new();
    for column in columns {
        by_id.insert(String::from(column.id), Rc::clone(column));
    }
    Rc::new(by_id)
}

impl Table {
    pub fn new(data: Vec<Rc<Vec<Value>>>, columns: Columns, pagination: Pagination) -> Self {
        Table {
            data: Rc::new(data),
            columns_by_id: by_id(&columns),
            columns,
            sorting: Rc::new(Vec::new()),
            column_filters: Rc::new(Vec::new()),
            global_filter: None,
            grouping: Rc::new(Vec::new()),
            expanded: Rc::new(Expanded::Rows(HashMap::new())),
            pagination,
            leaf_columns: Memo(None),
            leaf_columns_by_id: Memo(None),
            core: Memo(None),
            filtered: Memo(None),
            grouped: Memo(None),
            sorted: Memo(None),
            expanded_rows: Memo(None),
            paginated: Memo(None),
        }
    }

    /// The leaf columns in display order: the grouped ones first.
    fn all_leaf_columns(&mut self) -> Columns {
        if let Some(columns) = self.leaf_columns.get(&self.grouping) {
            return columns;
        }
        let grouping = &self.grouping;
        let columns = if grouping.is_empty() {
            Rc::clone(&self.columns)
        } else {
            let mut columns = Vec::new();
            for id in grouping.iter() {
                if let Some(column) = self.columns_by_id.get(id) {
                    columns.push(Rc::clone(column));
                }
            }
            for column in self.columns.iter() {
                if !grouping.iter().any(|id| id == column.id) {
                    columns.push(Rc::clone(column));
                }
            }
            Rc::new(columns)
        };
        self.leaf_columns.store(Rc::clone(&self.grouping), columns)
    }

    fn all_leaf_columns_by_id(&mut self) -> ColumnsById {
        let leaf_columns = self.all_leaf_columns();
        if let Some(columns) = self.leaf_columns_by_id.get(&leaf_columns) {
            return columns;
        }
        let columns = by_id(&leaf_columns);
        self.leaf_columns_by_id.store(leaf_columns, columns)
    }

    // Row models

    pub fn core_row_model(&mut self) -> Model {
        if let Some(model) = self.core.get(&self.data) {
            return model;
        }
        let model = row_models::core(self.columns.len(), &self.data);
        self.core.store(Rc::clone(&self.data), model)
    }

    pub fn filtered_row_model(&mut self) -> Model {
        let inputs = (
            self.core_row_model(),
            Rc::clone(&self.column_filters),
            self.global_filter.clone(),
        );
        if let Some(model) = self.filtered.get(&inputs) {
            return model;
        }
        let leaf_columns = self.all_leaf_columns();
        let (row_model, column_filters, global_filter) = &inputs;
        let model = row_models::filtered(
            row_model,
            column_filters,
            global_filter.as_deref(),
            &leaf_columns,
            &self.columns_by_id,
        );
        self.filtered.store(inputs, model)
    }

    pub fn grouped_row_model(&mut self) -> Model {
        let row_model = self.filtered_row_model();
        let inputs = (Rc::clone(&self.grouping), row_model);
        if let Some(model) = self.grouped.get(&inputs) {
            return model;
        }
        let model = row_models::grouped(
            &inputs.0,
            &inputs.1,
            self.columns.len(),
            &self.columns_by_id,
        );
        self.grouped.store(inputs, model)
    }

    pub fn sorted_row_model(&mut self) -> Model {
        let row_model = self.grouped_row_model();
        let inputs = (Rc::clone(&self.sorting), row_model);
        if let Some(model) = self.sorted.get(&inputs) {
            return model;
        }
        let model = row_models::sorted(&inputs.0, &inputs.1, &self.columns_by_id);
        self.sorted.store(inputs, model)
    }

    pub fn pre_paginated_row_model(&mut self) -> Model {
        let row_model = self.sorted_row_model();
        let inputs = (Rc::clone(&self.expanded), row_model);
        if let Some(model) = self.expanded_rows.get(&inputs) {
            return model;
        }
        let model = row_models::expanded(&inputs.0, &inputs.1);
        self.expanded_rows.store(inputs, model)
    }

    pub fn row_model(&mut self) -> Model {
        let inputs = (self.pre_paginated_row_model(), self.pagination);
        if let Some(model) = self.paginated.get(&inputs) {
            return model;
        }
        let model = row_models::paginated(&inputs.0, inputs.1);
        self.paginated.store(inputs, model)
    }

    // Setters: a slice that is equal to the current one leaves the current one in place.

    pub fn set_sorting(&mut self, sorting: Vec<ColumnSort>) {
        if *self.sorting != sorting {
            self.sorting = Rc::new(sorting);
        }
    }

    pub fn set_column_filters(
        &mut self,
        updater: impl FnOnce(&[ColumnFilter]) -> Vec<ColumnFilter>,
    ) {
        let columns = self.all_leaf_columns_by_id();
        let mut column_filters = updater(&self.column_filters);
        column_filters
            .retain(|filter| columns.get(&filter.id).is_none() || !filter.value.auto_remove());
        if *self.column_filters != column_filters {
            self.column_filters = Rc::new(column_filters);
        }
    }

    pub fn set_global_filter(&mut self, global_filter: Option<&str>) {
        self.global_filter = global_filter.map(Rc::from);
    }

    pub fn set_grouping(&mut self, grouping: Vec<String>) {
        if *self.grouping != grouping {
            self.grouping = Rc::new(grouping);
        }
    }

    /// The expanded state is replaced without a comparison, as upstream, where only `true` on
    /// `true` is no change.
    pub fn set_expanded(&mut self, expanded: Expanded) {
        if !matches!((&*self.expanded, &expanded), (Expanded::All, Expanded::All)) {
            self.expanded = Rc::new(expanded);
        }
    }

    pub fn set_pagination(&mut self, pagination: Pagination) {
        self.pagination = pagination;
    }
}
