#[derive(Clone, Copy)]
enum Shape {
    Dot,
    Circle(f64),
    Rect(f64, f64),
}
fn area(s: Shape) -> f64 {
    match s {
        Shape::Dot => 0.0,
        Shape::Circle(r) => 3.0 * r * r,
        Shape::Rect(a, b) => a * b,
    }
}
fn draw(cur: Shape, next: Shape, hover: bool) -> String {
    let shown = if hover { next } else { cur };
    match cur {
        Shape::Dot => format!("dot then {}", area(shown)),
        Shape::Circle(_) => format!("circle then {}", area(shown)),
        Shape::Rect(..) => format!("rect then {}", area(shown)),
    }
}
pub fn show() {
    println!(
        "{}; {}",
        draw(Shape::Dot, Shape::Rect(2.0, 3.0), true),
        draw(Shape::Circle(1.0), Shape::Dot, false)
    );
}
