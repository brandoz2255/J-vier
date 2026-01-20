use std::collections::HashMap;

pub struct Inventory {
    pub weapons: HashMap<String, Weapon>,
}

impl Inventory {
    pub fn new() -> Inventory {
        Inventory {
            weapons: HashMap::new(),
        }
    }

    pub fn add_weapon(&mut self, weapon: Weapon) {
        self.weapons.insert(weapon.name.clone(), weapon);
    }

    pub fn use_weapon(&self, weapon_name: &str) {
        if let Some(weapon) = self.weapons.get(weapon_name) {
            println!("Using {} (Damage: {})", weapon.name, weapon.damage);
        } else {
            println!("Weapon not found in inventory!");
        }
    }
}