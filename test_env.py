from Gridworld import Gridworld

print("--- Testing Static Mode ---")
game_static = Gridworld(size=4, mode='static')
print(game_static.display())

print("\n--- Testing Player Random Mode ---")
game_player = Gridworld(size=4, mode='player')
print(game_player.display())

print("\n--- Testing All Random Mode ---")
game_random = Gridworld(size=4, mode='random')
print(game_random.display())
