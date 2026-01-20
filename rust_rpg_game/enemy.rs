pub struct Enemy {
    pub name: String,
    pub health: i32,
    pub attack: i32,
    pub inventory: Inventory,
}

impl Enemy {
    pub fn new(name: String, health: i32, attack: i32) -> Enemy {
        Enemy {
            name,
            health,
            attack,
            inventory: Inventory::new(),
        }
    }

    pub fn attack(&self, target: &mut Player) {
        println!("{} attacks {} for {} damage!", self.name, target.name, self.attack);
        target.health -= self.attack;
    }
}