//! react/components/GridLayout.

use std::rc::Rc;

use mires_react::prelude::*;

use crate::collision::{all_collisions, bottom, find_item, position_of, with_layout_item};
use crate::constraints::{bound_layout, Constraints};
use crate::drag::{move_without_mutation, HorizontalDragBase, MoveRules, ResolvedStep};
use crate::grid_item::{grid_item, DragStep, Gesture, ItemHandlers, ItemSource, ResizeStep};
use crate::model::{
    Compactor, Direction, Geometry, GridCell, GridSize, Handle, Item, Layout, LayoutItem,
    Placeholder, Spacing,
};
use crate::positions::{PositionStrategy, StrategyKind};
use crate::react::{key_of, map_elements, use_latest};
use crate::shared::Shared;
use crate::state::{use_state, SetState};
use crate::sync::{
    index_by_id, is_equal_layout, is_same_children, is_same_layout, is_same_positions, rebound,
    synchronize, ItemsById,
};

const DEFAULT_COLS: f64 = 12.0;
const DEFAULT_MAX_ROWS: f64 = f64::INFINITY;

/// What the application sets. The grid completes it with the defaults.
#[derive(Clone, Default)]
pub struct GridConfig {
    pub cols: Option<f64>,
    pub row_height: Option<f64>,
    pub margin: Option<Shared<Spacing>>,
    pub container_padding: Option<Shared<Spacing>>,
    pub max_rows: Option<f64>,
    pub direction: Option<Direction>,
}

#[derive(Default)]
pub struct DragConfig {
    pub enabled: Option<bool>,
    pub bounded: Option<bool>,
    pub threshold: Option<f64>,
}

#[derive(Default)]
pub struct ResizeConfig {
    pub enabled: Option<bool>,
    pub handles: Option<Rc<Vec<Handle>>>,
}

#[derive(Clone)]
struct GridSettings {
    cols: f64,
    row_height: f64,
    margin: Shared<Spacing>,
    container_padding: Shared<Spacing>,
    max_rows: f64,
    direction: Direction,
}

impl From<&GridConfig> for GridSettings {
    fn from(config: &GridConfig) -> Self {
        let margin = config.margin.clone();
        let margin = margin.unwrap_or_else(|| Shared::new(Spacing { x: 10.0, y: 10.0 }));
        let container_padding = config.container_padding.clone();
        Self {
            cols: config.cols.unwrap_or(DEFAULT_COLS),
            row_height: config.row_height.unwrap_or(150.0),
            container_padding: container_padding.unwrap_or_else(|| margin.clone()),
            margin,
            max_rows: config.max_rows.unwrap_or(DEFAULT_MAX_ROWS),
            direction: config.direction.unwrap_or(Direction::Ltr),
        }
    }
}

#[derive(Clone, Copy)]
struct DragSettings {
    enabled: bool,
    bounded: bool,
    threshold: f64,
}

impl From<&DragConfig> for DragSettings {
    fn from(config: &DragConfig) -> Self {
        Self {
            enabled: config.enabled.unwrap_or(true),
            bounded: config.bounded.unwrap_or(false),
            threshold: config.threshold.unwrap_or(3.0),
        }
    }
}

#[derive(Clone)]
struct ResizeSettings {
    enabled: bool,
    handles: Rc<Vec<Handle>>,
}

impl From<&ResizeConfig> for ResizeSettings {
    fn from(config: &ResizeConfig) -> Self {
        let handles = config.handles.clone();
        Self {
            enabled: config.enabled.unwrap_or(true),
            handles: handles.unwrap_or_else(|| Rc::new(vec![Handle::Se])),
        }
    }
}

/// A step of a gesture as the application sees it: the layout, the item before and after the step,
/// and the placeholder.
pub struct GridStep<'a> {
    pub layout: &'a Layout,
    pub before: Option<&'a LayoutItem>,
    pub after: Option<&'a LayoutItem>,
    pub placeholder: Option<&'a Placeholder>,
    pub gesture: Gesture,
}

pub type StepHandler = Rc<dyn Fn(GridStep)>;

/// The application's gesture callbacks.
pub struct GridHandlers {
    pub on_drag_start: StepHandler,
    pub on_drag: StepHandler,
    pub on_drag_stop: StepHandler,
    pub on_resize_start: StepHandler,
    pub on_resize: StepHandler,
    pub on_resize_stop: StepHandler,
}

#[derive(Clone)]
pub struct GridOptions {
    pub width: f64,
    pub layout: Layout,
    pub grid: Shared<GridConfig>,
    pub drag: Shared<DragConfig>,
    pub resize: Shared<ResizeConfig>,
    pub strategy: PositionStrategy,
    pub constraints: Constraints,
    pub compactor: Option<Shared<Compactor>>,
    pub auto_size: bool,
    pub class_name: &'static str,
    pub style: Vec<(&'static str, String)>,
    pub on_layout_change: Callback<Layout>,
    pub handlers: Shared<GridHandlers>,
    pub children: ReactNode,
}

/// The last step of a gesture that left the layout as it was, for pointer moves within one cell.
struct SettledStep {
    key: String,
    layout: Layout,
    new_layout: Layout,
    moved: Item,
    placeholder: Shared<Placeholder>,
}

/// What the layout was last synchronised with.
#[derive(Clone)]
struct Synced {
    authored: Layout,
    children: ReactNode,
    cols: f64,
    max_rows: f64,
    compactor: Shared<Compactor>,
}

#[derive(Clone)]
struct HorizontalConfig {
    compactor: Shared<Compactor>,
    cols: f64,
}

/// What lives as long as the component.
#[derive(Clone, Copy)]
struct GridRefs {
    old_drag_item: Ref<Option<Item>>,
    old_resize_item: Ref<Option<Item>>,
    horizontal_base: Ref<Option<Rc<HorizontalDragBase>>>,
    settled: Ref<Option<Rc<SettledStep>>>,
    previous_layout: Ref<Layout>,
    synced: Ref<Synced>,
    previous_horizontal_config: Ref<HorizontalConfig>,
    // Of the latest render.
    layout: Ref<Layout>,
    items: Ref<Rc<ItemsById>>,
    active_drag: Ref<Option<Shared<Placeholder>>>,
    horizontal_config: Ref<HorizontalConfig>,
}

/// One render of the grid: what its handlers see.
struct GridView {
    options: GridOptions,
    /// The application's layout within the bounds of the grid.
    props_layout: Layout,
    layout: Layout,
    set_layout: SetState<Layout>,
    active_drag: Option<Shared<Placeholder>>,
    set_active_drag: SetState<Option<Shared<Placeholder>>>,
    set_resizing: SetState<bool>,
    cols: f64,
    max_rows: f64,
    compactor: Shared<Compactor>,
    rules: Shared<MoveRules>,
    refs: GridRefs,
    notify_layout_change: Callback<Layout>,
}

fn moved_item(before: &Layout, after: &Layout, item: &Item) -> Item {
    Rc::clone(position_of(before, item).map_or(item, |index| &after[index]))
}

fn start_drag(
    refs: GridRefs,
    set_active_drag: SetState<Option<Shared<Placeholder>>>,
    handlers: &GridHandlers,
    step: &DragStep,
) {
    let Some(item) = refs.items.with_ref(|items| items.get(&step.i).cloned()) else {
        return;
    };
    let layout = refs.layout.get();
    let HorizontalConfig { compactor, cols } = refs.horizontal_config.get();
    let base = HorizontalDragBase::new(&layout, &item, &compactor, cols);
    refs.settled.set(None);
    refs.old_drag_item
        .set(Some(Rc::new(LayoutItem::clone(&item))));
    refs.horizontal_base.set(base.map(Rc::new));
    let placeholder = Shared::new(Placeholder::of(&item));
    refs.active_drag.set(Some(placeholder.clone()));
    set_active_drag.set(Some(placeholder));
    (handlers.on_drag_start)(started(&layout, &item, step.gesture));
}

fn start_resize(
    refs: GridRefs,
    set_resizing: SetState<bool>,
    handlers: &GridHandlers,
    step: &ResizeStep,
) {
    let is_gesturing = refs.old_drag_item.with_ref(Option::is_some)
        || refs.old_resize_item.with_ref(Option::is_some);
    if step.gesture.event.is_key_press() && is_gesturing {
        return;
    }
    let Some(item) = refs.items.with_ref(|items| items.get(&step.i).cloned()) else {
        return;
    };
    refs.settled.set(None);
    refs.old_resize_item
        .set(Some(Rc::new(LayoutItem::clone(&item))));
    set_resizing.set(true);
    (handlers.on_resize_start)(started(&refs.layout.get(), &item, step.gesture));
}

fn started<'a>(layout: &'a Layout, item: &'a LayoutItem, gesture: Gesture) -> GridStep<'a> {
    GridStep {
        layout,
        before: Some(item),
        after: Some(item),
        placeholder: None,
        gesture,
    }
}

impl GridView {
    /// Brings the layout in step with new props.
    fn synchronize(&self) {
        if self.active_drag.is_some() {
            return;
        }
        let GridOptions {
            layout: authored,
            children,
            ..
        } = &self.options;
        let (cols, max_rows) = (self.cols, self.max_rows);
        let previous = self.refs.synced.get();
        let has_new_layout = !is_equal_layout(authored, &previous.authored);
        let has_new_bounds = cols != previous.cols || max_rows != previous.max_rows;
        let has_new_children = !is_same_children(*children, previous.children);
        if has_new_layout
            || has_new_bounds
            || has_new_children
            || !self.compactor.is_same(&previous.compactor)
        {
            let base = if has_new_layout {
                self.props_layout.clone()
            } else if has_new_bounds {
                rebound(&self.layout, &self.props_layout, *children, cols, max_rows)
            } else {
                self.layout.clone()
            };
            let next = synchronize(&base, *children, cols, max_rows, &self.compactor);
            if !is_equal_layout(&next, &self.layout) {
                self.set_layout.set(next);
            }
        }
        self.refs.synced.set(Synced {
            authored: authored.clone(),
            children: *children,
            cols,
            max_rows,
            compactor: self.compactor.clone(),
        });
    }

    fn item_of(&self, current: &Layout, i: &str) -> Option<Item> {
        if *current == self.layout {
            self.refs.items.with_ref(|items| items.get(i).cloned())
        } else {
            find_item(current, i).cloned()
        }
    }

    fn settled_step(&self, key: &str, current: &Layout) -> Option<Rc<SettledStep>> {
        self.refs
            .settled
            .get()
            .filter(|settled| settled.key == key && settled.layout == *current)
    }

    fn commit(&self, compacted: &Layout, placeholder: &Shared<Placeholder>) {
        self.refs.active_drag.set(Some(placeholder.clone()));
        self.refs.layout.set(compacted.clone());
        self.set_layout.set(compacted.clone());
        self.set_active_drag.set(Some(placeholder.clone()));
    }

    fn commit_step(
        &self,
        key: String,
        current: &Layout,
        step: ResolvedStep,
        placeholder: Shared<Placeholder>,
    ) {
        let ResolvedStep {
            new_layout,
            compacted,
            moved,
        } = step;
        if !is_same_positions(&compacted, current) {
            self.refs.settled.set(None);
            self.commit(&compacted, &placeholder);
            return;
        }
        let active = self.refs.active_drag.get();
        let is_unchanged = active.is_some_and(|active| *active == *placeholder);
        if !is_unchanged {
            self.commit(&compacted, &placeholder);
        }
        self.refs.settled.set(Some(Rc::new(SettledStep {
            key,
            layout: if is_unchanged {
                current.clone()
            } else {
                compacted
            },
            new_layout,
            moved,
            placeholder,
        })));
    }

    fn finish_gesture(&self, compacted: Layout) {
        self.refs.settled.set(None);
        self.refs.active_drag.set(None);
        self.set_active_drag.set(None);
        self.set_layout.set(compacted.clone());
        self.notify_layout_change.emit(compacted);
    }

    fn resolve_drag(&self, current: &Layout, item: &Item, to: GridCell) -> ResolvedStep {
        let (compactor, cols) = (&self.compactor, self.cols);
        let base = self.refs.horizontal_base.get();
        if let Some(base) = base.filter(|base| base.covers(current, item, compactor, cols)) {
            return base.resolve(to.x, to.y, compactor, cols);
        }
        let new_layout = move_without_mutation(current, item, to.x, to.y, *self.rules);
        ResolvedStep {
            compacted: compactor.compact(&new_layout, cols),
            moved: moved_item(current, &new_layout, item),
            new_layout,
        }
    }

    /// The item before the drag of `i`, the current layout, and the item in it.
    fn dragged(&self, i: &str) -> Option<(Item, Layout, Item)> {
        let old_item = self.refs.old_drag_item.get().filter(|old| *old.i == *i)?;
        let current = self.refs.layout.get();
        let item = self.item_of(&current, i)?;
        Some((old_item, current, item))
    }

    fn drag(&self, step: DragStep) {
        let DragStep { i, cell, gesture } = step;
        let Some((old_item, current, item)) = self.dragged(&i) else {
            return;
        };
        let send = |layout: &Layout, moved: &Item, placeholder: &Placeholder| {
            (self.options.handlers.on_drag)(GridStep {
                layout,
                before: Some(&old_item),
                after: Some(moved),
                placeholder: Some(placeholder),
                gesture,
            });
        };
        let key = format!("{i},{},{}", cell.x, cell.y);
        if let Some(settled) = self.settled_step(&key, &current) {
            send(&settled.new_layout, &settled.moved, &settled.placeholder);
            return;
        }
        let step = self.resolve_drag(&current, &item, cell);
        let placeholder = Shared::new(Placeholder::of(
            find_item(&step.compacted, &i).unwrap_or(&item),
        ));
        send(&step.new_layout, &step.moved, &placeholder);
        self.commit_step(key, &current, step, placeholder);
    }

    fn stop_drag(&self, step: DragStep) {
        let DragStep { i, cell, gesture } = step;
        let Some((old_item, current, item)) = self.dragged(&i) else {
            return;
        };
        let step = self.resolve_drag(&current, &item, cell);
        (self.options.handlers.on_drag_stop)(GridStep {
            layout: &step.compacted,
            before: Some(&old_item),
            after: Some(&step.moved),
            placeholder: None,
            gesture,
        });
        self.refs.old_drag_item.set(None);
        self.refs.horizontal_base.set(None);
        self.finish_gesture(step.compacted);
    }

    fn resolve_resize(
        &self,
        current: &Layout,
        item: &Item,
        size: GridSize,
        handle: Handle,
        send: impl Fn(&Layout, &Item, &Placeholder),
    ) -> Option<(ResolvedStep, Shared<Placeholder>)> {
        let (mut x, mut y) = (item.x.get(), item.y.get());
        let GridSize { mut w, mut h } = size;
        // A west or north handle moves the item, but not out of the grid.
        if handle.is_west() {
            x += item.w.get() - w;
            if x < 0.0 {
                x = 0.0;
                w = item.w.get();
            }
        }
        if handle.is_north() {
            y += item.h.get() - h;
            if y < 0.0 {
                y = 0.0;
                h = item.h.get();
            }
        }
        let is_blocked = self.compactor.prevent_collision && !self.compactor.allow_overlap && {
            let collisions = all_collisions(current, &item.with_geometry(x, y, w, h));
            collisions.iter().any(|other| other.i != item.i)
        };
        if is_blocked {
            (x, y) = (item.x.get(), item.y.get());
            (w, h) = (item.w.get(), item.h.get());
        }
        let (resized, copy) = with_layout_item(current, &item.i, |found| {
            let y = if handle.is_north() { y } else { found.y.get() };
            found.with_geometry(found.x.get(), y, w, h)
        })?;
        let resized = Shared::new(resized);
        let should_move = (handle.is_west() || handle.is_north()) && !is_blocked;
        let new_layout = if should_move {
            move_without_mutation(&resized, &copy, x, y, *self.rules)
        } else {
            resized.clone()
        };
        let moved = moved_item(&resized, &new_layout, &copy);
        // Read the moved item now: compaction moves the items of its input.
        let placeholder = Shared::new(Placeholder::of(&moved));
        send(&new_layout, &moved, &placeholder);
        let compacted = self.compactor.compact(&new_layout, self.cols);
        if let Some(item) = find_item(&compacted, &item.i) {
            if handle.is_north() {
                item.y.set(placeholder.y);
            }
        }
        let step = ResolvedStep {
            new_layout,
            compacted,
            moved,
        };
        Some((step, placeholder))
    }

    fn resized(&self, i: &str) -> Option<Item> {
        self.refs.old_resize_item.get().filter(|old| *old.i == *i)
    }

    fn resize(&self, step: ResizeStep) {
        let ResizeStep {
            i,
            size,
            handle,
            gesture,
        } = step;
        let current = self.refs.layout.get();
        let Some(old_item) = self.resized(&i) else {
            return;
        };
        let send = |layout: &Layout, moved: &Item, placeholder: &Placeholder| {
            (self.options.handlers.on_resize)(GridStep {
                layout,
                before: Some(&old_item),
                after: Some(moved),
                placeholder: Some(placeholder),
                gesture,
            });
        };
        let key = format!("{i},{},{},{}", size.w, size.h, handle.code());
        if let Some(settled) = self.settled_step(&key, &current) {
            send(&settled.new_layout, &settled.moved, &settled.placeholder);
        } else if let Some(item) = self.item_of(&current, &i) {
            let resolved = self.resolve_resize(&current, &item, size, handle, send);
            if let Some((step, placeholder)) = resolved {
                self.commit_step(key, &current, step, placeholder);
            }
        }
    }

    fn stop_resize(&self, step: ResizeStep) {
        let Some(old_item) = self.resized(&step.i) else {
            return;
        };
        let current = self.refs.layout.get();
        let compacted = self.compactor.compact(&current, self.cols);
        let item = if current == self.layout {
            self.item_of(&current, &step.i)
        } else {
            find_item(&compacted, &step.i).cloned()
        };
        (self.options.handlers.on_resize_stop)(GridStep {
            layout: &compacted,
            before: Some(&old_item),
            after: item.as_deref(),
            placeholder: None,
            gesture: step.gesture,
        });
        self.refs.old_resize_item.set(None);
        self.set_resizing.set(false);
        self.finish_gesture(compacted);
    }
}

/// A handler that stays the same callback and runs the one of the latest render.
fn use_event<T: 'static>(handler: impl Fn(T) + 'static) -> Callback<T> {
    let handler: Rc<dyn Fn(T)> = Rc::new(handler);
    let latest = use_latest(&handler);
    use_callback(move |step| (latest.get())(step), ())
}

fn use_grid_effects(view: &Rc<GridView>, set_mounted: SetState<bool>) {
    let refs = view.refs;
    let compactor = &view.compactor;
    let (cols, max_rows) = (view.cols, view.max_rows);
    let config = HorizontalConfig {
        compactor: compactor.clone(),
        cols,
    };
    use_effect(
        move || {
            refs.settled.set(None);
            let previous = refs.previous_horizontal_config.get();
            if config.cols != previous.cols || !config.compactor.is_same(&previous.compactor) {
                refs.horizontal_base.set(None);
                refs.previous_horizontal_config.set(config.clone());
            }
        },
        (compactor, cols, compactor.prevent_collision, &view.rules),
    );
    let mounted = Rc::clone(view);
    use_effect(
        move || {
            set_mounted.set(true);
            if !is_equal_layout(&mounted.layout, &mounted.props_layout) {
                mounted
                    .options
                    .on_layout_change
                    .emit(mounted.layout.clone());
            }
        },
        (),
    );
    let (layout, active_drag) = (&view.layout, view.active_drag.as_ref());
    let synced = Rc::clone(view);
    use_effect(
        move || synced.synchronize(),
        (
            &view.props_layout,
            view.options.children.as_value(),
            cols,
            max_rows,
            compactor,
            active_drag,
            layout,
        ),
    );
    let changed = Rc::clone(view);
    use_effect(
        move || {
            if changed.active_drag.is_none() {
                changed.notify_layout_change.emit(changed.layout.clone());
            }
        },
        (layout, active_drag, view.notify_layout_change),
    );
}

fn use_item_handlers(view: &Rc<GridView>) -> ItemHandlers {
    let refs = view.refs;
    let (set_active_drag, set_resizing) = (view.set_active_drag, view.set_resizing);
    let handlers = &view.options.handlers;
    let (for_drag, for_resize) = (handlers.clone(), handlers.clone());
    let (on_drag, on_drag_stop) = (Rc::clone(view), Rc::clone(view));
    let (on_resize, on_resize_stop) = (Rc::clone(view), Rc::clone(view));
    ItemHandlers {
        on_drag_start: use_callback(
            move |step| start_drag(refs, set_active_drag, &for_drag, &step),
            (handlers,),
        ),
        on_drag: use_event(move |step| on_drag.drag(step)),
        on_drag_stop: use_event(move |step| on_drag_stop.stop_drag(step)),
        on_resize_start: use_callback(
            move |step| start_resize(refs, set_resizing, &for_resize, &step),
            (handlers,),
        ),
        on_resize: use_event(move |step| on_resize.resize(step)),
        on_resize_stop: use_event(move |step| on_resize_stop.stop_resize(step)),
    }
}

/// `props_layout` is the application's layout within the bounds of the grid.
#[component(render = "react", no_memo)]
fn GridLayoutCore(options: GridOptions, props_layout: Layout) -> Element {
    let GridSettings {
        cols,
        row_height,
        margin,
        container_padding,
        max_rows,
        direction,
    } = use_settings(&options.grid);
    let drag: DragSettings = use_settings(&options.drag);
    let resize: ResizeSettings = use_settings(&options.resize);
    let compactor = options.compactor.clone().unwrap_or_else(default_compactor);
    let uses_transforms = options.strategy.kind == StrategyKind::Transform;
    let children = options.children;
    let geometry = Geometry {
        cols,
        margin: margin.clone(),
        max_rows,
        row_height,
        container_width: options.width,
        container_padding: container_padding.clone(),
        direction,
    };

    let (mounted, set_mounted) = use_state(|| false);
    let initial = (props_layout.clone(), compactor.clone());
    let (layout, set_layout) =
        use_state(move || synchronize(&initial.0, children, cols, max_rows, &initial.1));
    let (active_drag, set_active_drag) = use_state(|| None::<Shared<Placeholder>>);
    let (resizing, set_resizing) = use_state(|| false);
    let indexed = layout.clone();
    let items = use_memo(move || Rc::new(index_by_id(&indexed)), (&layout,)).get();
    let config = HorizontalConfig {
        compactor: compactor.clone(),
        cols,
    };
    let refs = GridRefs {
        old_drag_item: use_ref(|| None),
        old_resize_item: use_ref(|| None),
        horizontal_base: use_ref(|| None),
        settled: use_ref(|| None),
        previous_layout: use_ref(|| layout.clone()),
        synced: use_ref(|| Synced {
            authored: options.layout.clone(),
            children,
            cols,
            max_rows,
            compactor: compactor.clone(),
        }),
        previous_horizontal_config: use_ref(|| config.clone()),
        layout: use_latest(&layout),
        items: use_latest(&items),
        active_drag: use_latest(&active_drag),
        horizontal_config: use_latest(&config),
    };
    let (kind, prevent_collision, allow_overlap) = (
        compactor.kind,
        compactor.prevent_collision,
        compactor.allow_overlap,
    );
    let rules = use_memo(
        move || {
            Shared::new(MoveRules {
                kind,
                prevent_collision,
                allow_overlap,
            })
        },
        (kind as u32, prevent_collision, allow_overlap),
    );
    let on_layout_change = options.on_layout_change;
    let notify_layout_change = use_callback(
        move |next: Layout| {
            if !is_same_layout(&next, &refs.previous_layout.get()) {
                refs.previous_layout.set(next.clone());
                on_layout_change.emit(next);
            }
        },
        on_layout_change,
    );
    let view = Rc::new(GridView {
        options,
        props_layout,
        layout: layout.clone(),
        set_layout,
        active_drag: active_drag.clone(),
        set_active_drag,
        set_resizing,
        cols,
        max_rows,
        compactor,
        rules: rules.get(),
        refs,
        notify_layout_change,
    });
    use_grid_effects(&view, set_mounted);
    let options = &view.options;
    let deps = (&layout, row_height, &margin, &container_padding);
    let (gap, padding) = (margin.y, container_padding.y);
    let measured = layout.clone();
    let container_height = use_memo(
        move || {
            let rows = bottom(&measured);
            format!(
                "{}px",
                rows * row_height + (rows - 1.0) * gap + padding * 2.0
            )
        },
        deps,
    );
    let handlers = use_item_handlers(&view);

    let render_item = |child: Element| {
        let item = items.get(key_of(child)?)?;
        let is_draggable = item.is_draggable.unwrap_or(!item.is_static && drag.enabled);
        let source = ItemSource {
            geometry: geometry.clone(),
            item: Rc::clone(item),
            x: item.x.get(),
            y: item.y.get(),
            w: item.w.get(),
            h: item.h.get(),
            class_name: None,
            handlers: Some(handlers),
            is_draggable,
            is_resizable: item
                .is_resizable
                .unwrap_or(!item.is_static && resize.enabled),
            is_bounded: is_draggable && drag.bounded && item.is_bounded.unwrap_or(true),
            css_transforms: uses_transforms && mounted,
            strategy: options.strategy.clone(),
            drag_threshold: drag.threshold,
            resize_handles: Rc::clone(item.resize_handles.as_ref().unwrap_or(&resize.handles)),
            constraints: Rc::clone(&options.constraints),
            child,
        };
        Some(grid_item(Some(&item.i), source))
    };
    let placeholder = active_drag.as_deref().map(|at| {
        let source = ItemSource {
            geometry: geometry.clone(),
            item: Rc::new(LayoutItem::new(Rc::clone(&at.i), at.x, at.y, at.w, at.h)),
            x: at.x,
            y: at.y,
            w: at.w,
            h: at.h,
            class_name: Some(
                classes!("react-grid-placeholder", resizing => "placeholder-resizing"),
            ),
            handlers: None,
            is_draggable: false,
            is_resizable: false,
            is_bounded: false,
            css_transforms: uses_transforms,
            strategy: options.strategy.clone(),
            drag_threshold: 0.0,
            resize_handles: Rc::new(vec![Handle::Se]),
            constraints: Rc::clone(&options.constraints),
            child: rsx! { <div /> },
        };
        grid_item(None, source)
    });
    let height = if options.auto_size {
        container_height.get()
    } else {
        String::new()
    };
    let mut style = Style::new().set("height", height);
    for (name, value) in &options.style {
        style = style.set(name, value);
    }
    rsx! {
        <div
            dir={(direction == Direction::Rtl).then_some("rtl")}
            class={classes!("react-grid-layout", options.class_name)}
            style={style}
        >
            {map_elements(children, render_item)}
            {placeholder}
        </div>
    }
}

/// A partial configuration, completed with the defaults.
fn use_settings<C, S>(config: &Shared<C>) -> S
where
    C: 'static,
    S: Clone + for<'a> From<&'a C> + 'static,
{
    let partial = config.clone();
    use_memo(move || S::from(&partial), (config,)).get()
}

/// The grid compares compactors by identity, so that the default one is a single record.
fn default_compactor() -> Shared<Compactor> {
    thread_local! {
        static DEFAULT: Shared<Compactor> = Shared::new(Compactor::default());
    }
    DEFAULT.with(Shared::clone)
}

#[component(render = "react", no_memo)]
pub fn GridLayout(options: GridOptions) -> Element {
    let authored = options.layout.clone();
    let cols = options.grid.cols.unwrap_or(DEFAULT_COLS);
    let max_rows = options.grid.max_rows.unwrap_or(DEFAULT_MAX_ROWS);
    let layout = use_memo(
        move || bound_layout(&authored, cols, max_rows),
        (&options.layout, cols, max_rows),
    );
    rsx! { <GridLayoutCore options={options} props_layout={layout.get()} /> }
}
