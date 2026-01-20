fn main() {
    println!("NPC: Hello! What's your name?");
    let mut input = String::new();
    std::io::stdin().read_line(&mut input).expect("Failed to read");
    println!("NPC: Hello, {}!", input.trim());
  }