pub struct Player {
    pub name: String,
    pub health: i32,
    pub attack: i32,
    pub inventory: Inventory,
}

impl Player {
    pub fn new(name: String, health: i32, attack: i32) -> Player {
        Player {
            name,
            health,
            attack,
            inventory: Inventory::new(),
        }
    }

    pub fn attack(&self, target: &mut Enemy) {
        println!("{} attacks {} for {} damage!", self.name, target.name, self.attack);
        target.health -= self.attack;
    }

    pub fn add_weapon(&mut self, weapon: Weapon) {
        self.inventory.add_weapon(weapon);
    }
}