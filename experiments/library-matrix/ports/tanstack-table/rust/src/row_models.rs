//! The row models. Each function computes one model from its inputs; `Table` memoises them.

use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::OnceCell;
use core::cmp::Ordering;

use mires::collections::{HashMap, HashSet};

use crate::filter_fns::{FilterValue, ResolvedFilter};
use crate::row::{Group, Mark, Marks, Row, Rows};
use crate::sort_fns::compare;
use crate::value::{Column, FilterFn, SortUndefined, Value};

pub type RowsById = Rc<HashMap<String, Rc<Row>>>;
pub type Columns = Rc<Vec<Rc<Column>>>;
pub type ColumnsById = Rc<HashMap<String, Rc<Column>>>;

pub struct RowModel {
    pub rows: Rows,
    pub flat_rows: Rows,
    pub rows_by_id: RowsById,
}

#[derive(Clone, PartialEq)]
pub struct ColumnSort {
    pub id: String,
    pub desc: bool,
}

#[derive(Clone, PartialEq)]
pub struct ColumnFilter {
    pub id: String,
    pub value: FilterValue,
}

#[derive(Clone, Copy, PartialEq)]
pub struct Pagination {
    pub page_index: usize,
    pub page_size: usize,
}

pub enum Expanded {
    All,
    Rows(HashMap<String, bool>),
}

pub fn core(column_count: usize, data: &[Rc<Vec<Value>>]) -> Rc<RowModel> {
    let mut rows = Vec::new();
    let mut flat_rows = Vec::new();
    let mut rows_by_id = HashMap::new();
    for (index, original) in data.iter().enumerate() {
        let row = Rc::new(Row::new(
            column_count,
            index.to_string(),
            Rc::clone(original),
            index,
            0,
            None,
        ));
        flat_rows.push(Rc::clone(&row));
        rows_by_id.insert(row.id.clone(), Rc::clone(&row));
        rows.push(row);
    }
    Rc::new(RowModel {
        rows: Rc::new(rows),
        flat_rows: Rc::new(flat_rows),
        rows_by_id: Rc::new(rows_by_id),
    })
}

// Filtering

const MAX_LEAF_ROW_FILTER_DEPTH: usize = 100;

/// `leaf_columns` are the columns in display order.
pub fn filtered(
    row_model: &Rc<RowModel>,
    column_filters: &[ColumnFilter],
    global_filter: Option<&str>,
    leaf_columns: &[Rc<Column>],
    columns_by_id: &HashMap<String, Rc<Column>>,
) -> Rc<RowModel> {
    let column_count = leaf_columns.len();
    let global_filter = global_filter.unwrap_or("");
    if row_model.rows.is_empty() || (column_filters.is_empty() && global_filter.is_empty()) {
        for row in row_model.flat_rows.iter() {
            *row.marks.borrow_mut() = Rc::new(Marks::new(column_count));
        }
        return Rc::clone(row_model);
    }

    let mut resolved_column_filters = Vec::new();
    let mut filterable_slots = Vec::new();
    for filter in column_filters {
        if let Some(column) = columns_by_id.get(&filter.id) {
            filterable_slots.push(column.index);
            resolved_column_filters.push(ResolvedFilter::new(
                Rc::clone(column),
                column.filter_fn,
                &filter.value,
            ));
        }
    }
    let mut resolved_global_filters = Vec::new();
    let global_slot = column_count;
    if !global_filter.is_empty() {
        let value = FilterValue::Search(String::from(global_filter));
        for column in leaf_columns {
            if column.enable_global_filter {
                resolved_global_filters.push(ResolvedFilter::new(
                    Rc::clone(column),
                    FilterFn::IncludesString,
                    &value,
                ));
            }
        }
        if !resolved_global_filters.is_empty() {
            filterable_slots.push(global_slot);
        }
    }

    for row in row_model.flat_rows.iter() {
        let mut marks = Marks::new(column_count);
        for filter in &resolved_column_filters {
            marks.filters[filter.column.index] = filter.mark(row);
        }
        for filter in &resolved_global_filters {
            let mark = filter.mark(row);
            marks.filters[global_slot] = mark;
            if mark == Mark::Passed {
                break;
            }
        }
        *row.marks.borrow_mut() = Rc::new(marks);
    }

    let mut filter = RootFilter {
        filterable_slots,
        column_count,
        flat_rows: Vec::new(),
        rows_by_id: HashMap::new(),
    };
    let rows = filter.filter_rows(&row_model.rows, 0);
    Rc::new(RowModel {
        rows,
        flat_rows: Rc::new(filter.flat_rows),
        rows_by_id: Rc::new(filter.rows_by_id),
    })
}

/// Keeps the rows that no filter rejected, from the root down.
struct RootFilter {
    filterable_slots: Vec<usize>,
    column_count: usize,
    flat_rows: Vec<Rc<Row>>,
    rows_by_id: HashMap<String, Rc<Row>>,
}

impl RootFilter {
    fn passes(&self, row: &Row) -> bool {
        let marks = row.marks.borrow();
        for &slot in &self.filterable_slots {
            if marks.filters[slot] == Mark::Failed {
                return false;
            }
        }
        true
    }

    fn add(&mut self, row: &Rc<Row>) {
        self.flat_rows.push(Rc::clone(row));
        self.rows_by_id.insert(row.id.clone(), Rc::clone(row));
    }

    fn filter_rows(&mut self, rows: &[Rc<Row>], depth: usize) -> Rows {
        let mut filtered_rows = Vec::new();
        for row in rows {
            if !self.passes(row) {
                continue;
            }
            if row.has_sub_rows() && depth < MAX_LEAF_ROW_FILTER_DEPTH {
                let new_row = Rc::new(Row::new(
                    self.column_count,
                    row.id.clone(),
                    Rc::clone(&row.original),
                    row.index,
                    row.depth.get(),
                    row.parent_id.borrow().clone(),
                ));
                *new_row.marks.borrow_mut() = Rc::clone(&row.marks.borrow());
                filtered_rows.push(Rc::clone(&new_row));
                self.add(&new_row);
                let sub_rows = self.filter_rows(&row.sub_rows.borrow(), depth + 1);
                *new_row.sub_rows.borrow_mut() = sub_rows;
            } else {
                filtered_rows.push(Rc::clone(row));
                self.add(row);
                if row.has_sub_rows() {
                    self.add_sub_rows(row);
                }
            }
        }
        Rc::new(filtered_rows)
    }

    fn add_sub_rows(&mut self, row: &Row) {
        for row in row.sub_rows.borrow().iter() {
            self.add(row);
            if row.has_sub_rows() {
                self.add_sub_rows(row);
            }
        }
    }
}

// Grouping

fn reset_row_relationships(rows: &[Rc<Row>], depth: usize, parent_id: Option<&Rc<str>>) {
    for row in rows {
        row.depth.set(depth);
        *row.parent_id.borrow_mut() = parent_id.cloned();
        if row.has_sub_rows() {
            let id = Rc::from(row.id.as_str());
            reset_row_relationships(&row.sub_rows.borrow(), depth + 1, Some(&id));
        }
    }
}

/// Appends the leaf rows below `rows`.
fn collect_leaf_rows(rows: &[Rc<Row>], result: &mut Vec<Rc<Row>>) {
    for row in rows {
        if row.has_sub_rows() {
            collect_leaf_rows(&row.sub_rows.borrow(), result);
        } else {
            result.push(Rc::clone(row));
        }
    }
}

pub fn grouped(
    grouping: &[String],
    row_model: &Rc<RowModel>,
    column_count: usize,
    columns_by_id: &HashMap<String, Rc<Column>>,
) -> Rc<RowModel> {
    if row_model.rows.is_empty() || grouping.is_empty() {
        reset_row_relationships(&row_model.rows, 0, None);
        return Rc::clone(row_model);
    }
    let mut existing_grouping = Vec::new();
    for id in grouping {
        if let Some(column) = columns_by_id.get(id) {
            existing_grouping.push(Rc::clone(column));
        }
    }
    let mut grouper = Grouper {
        grouping: Rc::new(existing_grouping),
        source: row_model,
        column_count,
        flat_rows: Vec::new(),
        rows_by_id: HashMap::new(),
        indexed: true,
    };
    let rows = grouper.group_up_recursively(&row_model.rows, 0, None);
    Rc::new(RowModel {
        rows,
        flat_rows: Rc::new(grouper.flat_rows),
        rows_by_id: Rc::new(grouper.rows_by_id),
    })
}

/// The rows with one value of the grouping column.
struct GroupRows {
    key: String,
    rows: Vec<Rc<Row>>,
    has_sub_rows: bool,
}

struct Grouper<'a> {
    grouping: Columns,
    source: &'a RowModel,
    column_count: usize,
    flat_rows: Vec<Rc<Row>>,
    rows_by_id: HashMap<String, Rc<Row>>,
    /// Whether the rows of the first level are the source rows in order, ungrouped and complete.
    indexed: bool,
}

impl Grouper<'_> {
    fn append_rows(
        &mut self,
        rows: &[Rc<Row>],
        depth: usize,
        parent_id: Option<&Rc<str>>,
        mut leaves: Option<&mut Vec<Rc<Row>>>,
    ) -> Rows {
        for row in rows {
            row.depth.set(depth);
            if let Some(parent_id) = parent_id {
                *row.parent_id.borrow_mut() = Some(Rc::clone(parent_id));
            }
            self.flat_rows.push(Rc::clone(row));
            self.rows_by_id.insert(row.id.clone(), Rc::clone(row));
            if row.has_sub_rows() {
                let sub_rows = Rc::clone(&row.sub_rows.borrow());
                let sub_rows = self.append_rows(&sub_rows, depth + 1, None, leaves.as_deref_mut());
                *row.sub_rows.borrow_mut() = sub_rows;
            } else if let Some(leaves) = leaves.as_deref_mut() {
                leaves.push(Rc::clone(row));
            }
        }
        Rc::new(rows.to_vec())
    }

    fn group_up_recursively(
        &mut self,
        rows: &[Rc<Row>],
        depth: usize,
        parent_id: Option<&Rc<str>>,
    ) -> Rows {
        if depth >= self.grouping.len() {
            return self.append_rows(rows, depth, None, None);
        }
        let column = Rc::clone(&self.grouping[depth]);
        // The groups in the order of their first rows, and where each key's group is.
        let mut groups: Vec<GroupRows> = Vec::new();
        let mut group_indexes: HashMap<String, usize> = HashMap::new();
        for (index, row) in rows.iter().enumerate() {
            if depth == 0 && self.indexed {
                let id = index.to_string();
                match self.source.rows_by_id.get(&id) {
                    Some(source) if Rc::ptr_eq(source, row) => {
                        self.rows_by_id.insert(id, Rc::clone(row));
                    }
                    _ => self.indexed = false,
                }
            }
            let key = row.get_value(&column).to_text();
            let group_index = match group_indexes.get(&key) {
                Some(&group_index) => group_index,
                None => {
                    let group_index = groups.len();
                    group_indexes.insert(key.clone(), group_index);
                    groups.push(GroupRows {
                        key,
                        rows: Vec::new(),
                        has_sub_rows: false,
                    });
                    group_index
                }
            };
            let group = &mut groups[group_index];
            group.rows.push(Rc::clone(row));
            if row.has_sub_rows() {
                group.has_sub_rows = true;
                self.indexed = false;
            }
        }
        let mut group_rows = Vec::new();
        for (index, group) in groups.into_iter().enumerate() {
            group_rows.push(self.group_row(group, index, &column, depth, parent_id));
        }
        Rc::new(group_rows)
    }

    fn group_row(
        &mut self,
        group: GroupRows,
        index: usize,
        column: &Rc<Column>,
        depth: usize,
        parent_id: Option<&Rc<str>>,
    ) -> Rc<Row> {
        let GroupRows {
            key,
            rows,
            has_sub_rows,
        } = group;
        let id: Rc<str> = Rc::from(match parent_id {
            Some(parent_id) => format!("{parent_id}>{}:{key}", column.id),
            None => format!("{}:{key}", column.id),
        });
        let rows = Rc::new(rows);
        let flat_index = self.flat_rows.len();
        // A placeholder until the group's own row exists.
        self.flat_rows.push(Rc::clone(&rows[0]));
        let mut leaves = Vec::new();
        let sub_rows = if depth + 1 < self.grouping.len() {
            let sub_rows = self.group_up_recursively(&rows, depth + 1, Some(&id));
            if has_sub_rows {
                collect_leaf_rows(&rows, &mut leaves);
            }
            sub_rows
        } else if self.indexed {
            for row in rows.iter() {
                row.depth.set(depth + 1);
                *row.parent_id.borrow_mut() = Some(Rc::clone(&id));
                self.flat_rows.push(Rc::clone(row));
            }
            Rc::new(rows.to_vec())
        } else {
            let leaves = has_sub_rows.then_some(&mut leaves);
            self.append_rows(&rows, depth + 1, Some(&id), leaves)
        };
        let leaf_rows = if has_sub_rows {
            Rc::new(leaves)
        } else {
            Rc::clone(&rows)
        };
        let mut row = Row::new(
            self.column_count,
            String::from(&*id),
            Rc::clone(&leaf_rows[0].original),
            index,
            depth,
            parent_id.cloned(),
        );
        *row.sub_rows.borrow_mut() = Rc::clone(&sub_rows);
        row.group = Some(Rc::new(Group {
            grouping_column: Rc::clone(column),
            grouping_value: key,
            leaf_rows,
            grouping: Rc::clone(&self.grouping),
            depth,
            rows,
            sub_rows,
            caches: Rc::clone(&row.caches),
            aggregation_values: OnceCell::new(),
        }));
        let row = Rc::new(row);
        self.flat_rows[flat_index] = Rc::clone(&row);
        self.rows_by_id.insert(row.id.clone(), Rc::clone(&row));
        row
    }
}

// Sorting

struct ResolvedSort {
    column: Rc<Column>,
    desc: bool,
}

fn compare_rows(sorting: &[ResolvedSort], row_a: &Row, row_b: &Row) -> Ordering {
    for entry in sorting {
        let column = &*entry.column;
        let mut order = Ordering::Equal;
        if column.sort_undefined == SortUndefined::Last {
            let a_undefined = row_a.get_value(column).is_undefined();
            let b_undefined = row_b.get_value(column).is_undefined();
            if a_undefined && b_undefined {
                continue;
            }
            if a_undefined {
                order = Ordering::Greater;
            } else if b_undefined {
                order = Ordering::Less;
            }
        }
        if order == Ordering::Equal {
            order = compare(row_a, row_b, column);
        }
        if order != Ordering::Equal {
            return if entry.desc == column.invert_sorting {
                order
            } else {
                order.reverse()
            };
        }
    }
    row_a.index.cmp(&row_b.index)
}

pub fn sorted(
    sorting: &[ColumnSort],
    row_model: &Rc<RowModel>,
    columns_by_id: &HashMap<String, Rc<Column>>,
) -> Rc<RowModel> {
    let mut resolved_sorting = Vec::new();
    for sort in sorting {
        if let Some(column) = columns_by_id.get(&sort.id) {
            resolved_sorting.push(ResolvedSort {
                column: Rc::clone(column),
                desc: sort.desc,
            });
        }
    }
    if row_model.rows.is_empty() || resolved_sorting.is_empty() {
        return Rc::clone(row_model);
    }
    let mut flat_rows = Vec::new();
    let rows = sort_data(&row_model.rows, &resolved_sorting, &mut flat_rows);
    Rc::new(RowModel {
        rows,
        flat_rows: Rc::new(flat_rows),
        rows_by_id: Rc::clone(&row_model.rows_by_id),
    })
}

/// Returns the sorted rows, or `rows` itself when no row moved or changed.
fn sort_data(rows: &Rows, sorting: &[ResolvedSort], flat_rows: &mut Vec<Rc<Row>>) -> Rows {
    let mut sorted_data = rows.to_vec();
    sorted_data.sort_by(|a, b| compare_rows(sorting, a, b));
    let mut changed = false;
    for index in 0..sorted_data.len() {
        let row = Rc::clone(&sorted_data[index]);
        if !Rc::ptr_eq(&row, &rows[index]) {
            changed = true;
        }
        let flat_index = flat_rows.len();
        flat_rows.push(Rc::clone(&row));
        if row.has_sub_rows() {
            let sub_rows = row.sub_rows.borrow();
            let sorted_sub_rows = sort_data(&sub_rows, sorting, flat_rows);
            if !Rc::ptr_eq(&sorted_sub_rows, &sub_rows) {
                let cloned = Rc::new(row.with_sub_rows(sorted_sub_rows));
                sorted_data[index] = Rc::clone(&cloned);
                flat_rows[flat_index] = cloned;
                changed = true;
            }
        }
    }
    if changed {
        Rc::new(sorted_data)
    } else {
        Rc::clone(rows)
    }
}

// Expanding

pub fn expanded(expanded: &Expanded, row_model: &Rc<RowModel>) -> Rc<RowModel> {
    let nothing_expanded = match expanded {
        Expanded::All => false,
        Expanded::Rows(ids) => ids.is_empty(),
    };
    if row_model.rows.is_empty() || nothing_expanded {
        return Rc::clone(row_model);
    }
    let mut rows = Vec::new();
    expand_rows(&row_model.rows, expanded, &mut rows);
    Rc::new(RowModel {
        rows: Rc::new(rows),
        flat_rows: Rc::clone(&row_model.flat_rows),
        rows_by_id: Rc::clone(&row_model.rows_by_id),
    })
}

fn expand_rows(rows: &[Rc<Row>], expanded: &Expanded, result: &mut Vec<Rc<Row>>) {
    for row in rows {
        result.push(Rc::clone(row));
        if row.has_sub_rows() {
            let is_expanded = match expanded {
                Expanded::All => true,
                Expanded::Rows(ids) => ids.get(&row.id).is_some_and(|&expanded| expanded),
            };
            if is_expanded {
                expand_rows(&row.sub_rows.borrow(), expanded, result);
            }
        }
    }
}

// Pagination

pub fn paginated(row_model: &Rc<RowModel>, pagination: Pagination) -> Rc<RowModel> {
    let length = row_model.rows.len();
    if length == 0 {
        return Rc::clone(row_model);
    }
    let start = (pagination.page_size * pagination.page_index).min(length);
    let end = (start + pagination.page_size).min(length);
    let rows = row_model.rows[start..end].to_vec();
    let mut flat_rows = Vec::new();
    flatten_rows(&rows, &mut HashSet::new(), &mut flat_rows);
    Rc::new(RowModel {
        rows: Rc::new(rows),
        flat_rows: Rc::new(flat_rows),
        rows_by_id: Rc::clone(&row_model.rows_by_id),
    })
}

fn flatten_rows(rows: &[Rc<Row>], seen: &mut HashSet<String>, flat_rows: &mut Vec<Rc<Row>>) {
    for row in rows {
        if seen.insert(row.id.clone()) {
            flat_rows.push(Rc::clone(row));
            if row.has_sub_rows() {
                flatten_rows(&row.sub_rows.borrow(), seen, flat_rows);
            }
        }
    }
}
