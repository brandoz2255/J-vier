#pragma once
#include &lt;string&gt;

class Player {
public:
    Player();
    void attack(class NPC& npc);
    int getAttackPower() const;
    int getHealth() const;
private:
    int health;
    int attackPower;
};