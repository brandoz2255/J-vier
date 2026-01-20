mod player;
mod npc;
mod enemy;
mod weapon;
mod inventory;

use player::Player;
use enemy::Enemy;

fn main() {
    // Create player
    let mut player = Player::new("Hero".to_string(), 100, 20);
    
    // Create enemy
    let mut enemy = Enemy::new("Goblin".to_string(), 50, 10);
    
    // Player attacks enemy
    player.attack(&mut enemy);
    
    // Enemy attacks player
    enemy.attack(&mut player);
    
    // Print status
    println!("Player HP: {}", player.health);
    println!("Enemy HP: {}", enemy.health);
}