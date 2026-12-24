#[path = "../../native.rs"]
mod native;

fn main() {
    native::measure(lane_fjadra::run);
}
