#include &quot;NPC.h&quot;
#include &lt;iostream&gt;

NPC::NPC(const std::string& name, int health, int attack) 
    : name(name), health(health), attackPower(attack) {}

void NPC::takeDamage(int damage) {
    health -= damage;
    std::cout &lt;&lt; name &lt;&lt; &quot; takes &quot; &lt;&lt; damage &lt;&lt; &quot; damage! Health: &quot; &lt;&lt; health &lt;&lt; std::endl;
    if (health &lt;= 0) {
        std::cout &lt;&lt; name &lt;&lt; &quot; is defeated!&quot; &lt;&lt; std::endl;
    }
}

int NPC::getHealth() const {
    return health;
}

std::string NPC::getName() const {
    return name;
}