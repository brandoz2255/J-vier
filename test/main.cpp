#include &quot;Player.h&quot;
#include &quot;NPC.h&quot;
#include &lt;iostream&gt;

int main() {
    Player player;
    NPC goblin(&quot;Goblin&quot;, 50, 10);
    NPC orc(&quot;Orc&quot;, 100, 20);

    std::cout &lt;&lt; &quot;Welcome, Warlord!&quot; &lt;&lt; std::endl;
    
    std::cout &lt;&lt; &quot;\nEncountering &quot; &lt;&lt; goblin.getName() &lt;&lt; &quot;!&quot; &lt;&lt; std::endl;
    player.attack(goblin);
    goblin.takeDamage(player.getAttackPower());
    
    std::cout &lt;&lt; &quot;\nEncountering &quot; &lt;&lt; orc.getName() &lt;&lt; &quot;!&quot; &lt;&lt; std::endl;
    player.attack(orc);
    orc.takeDamage(player.getAttackPower());

    return 0;
}