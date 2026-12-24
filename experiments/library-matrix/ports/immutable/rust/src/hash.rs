//! Hash.js of Immutable.js 5.2.1 for the two key kinds of the contract.

/// What the map needs of a key: `hash`, `hashCollisionKey` and `is` (`Eq`).
pub trait Key: Clone + Eq {
    fn hash(&self) -> i32;

    /// The secondary hash that indexes a large collision node.
    fn hash_collision(&self) -> i32;
}

/// Copies the sign bit into bit 30, so every hash is a 31-bit small integer.
fn smi(i32: i32) -> i32 {
    ((i32 as u32 >> 1) as i32 & 0x4000_0000) | (i32 & !0x4000_0000)
}

fn polynomial(base: i32, text: &str) -> i32 {
    text.bytes().fold(0i32, |hashed, byte| {
        base.wrapping_mul(hashed).wrapping_add(i32::from(byte))
    })
}

impl Key for String {
    /// `hashString`, the JVM's string hash.
    fn hash(&self) -> i32 {
        smi(polynomial(31, self))
    }

    /// Immutable draws an odd base at random per process. This is the fallback of its formula.
    fn hash_collision(&self) -> i32 {
        polynomial(0x9e37, self)
    }
}

impl Key for i32 {
    /// `hashNumber` of an int32.
    fn hash(&self) -> i32 {
        smi(*self)
    }

    fn hash_collision(&self) -> i32 {
        smi(*self)
    }
}
