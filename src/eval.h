// Hand-written evaluation. It bootstraps the first training games and is the fallback without a network.
#pragma once
#include "position.h"

void init_eval();
int hand_eval(const Position& pos);  // centipawns, from the side to move
