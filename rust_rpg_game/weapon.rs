pub struct Weapon {
    pub name: String,
    pub damage: i32,
    pub weapon_type: String,
}

impl Weapon {
    pub fn new(name: &str, damage: i32, weapon_type: &str) -> Weapon {
        Weapon {
            name: name.to_string(),
            damage,
            weapon_type: weapon_type.to_string(),
        }
    }
}