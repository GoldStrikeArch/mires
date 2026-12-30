#[derive(Debug, Clone, PartialEq)]
struct Addr {
    street: String,
    no: u32,
}
#[derive(Debug, Clone, PartialEq)]
struct Person {
    name: String,
    addr: Addr,
}
#[derive(Debug, Clone, PartialEq)]
struct Company {
    boss: Person,
    size: u32,
}
pub fn show() {
    let mut b = Box::new(Company {
        boss: Person {
            name: "Ann".into(),
            addr: Addr {
                street: "Old".into(),
                no: 1,
            },
        },
        size: 3,
    });
    let old = b.boss;
    b.boss = Person {
        name: "Bob".into(),
        addr: Addr {
            street: "B".into(),
            no: 5,
        },
    };
    println!("{} {}", old.name, b.boss.name);
}
