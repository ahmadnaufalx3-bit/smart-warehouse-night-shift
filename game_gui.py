"""Default GUI entry point for the Smart Warehouse survival game."""
import sys
from night_shift import NightShift

if __name__ == "__main__":
    game = NightShift()
    if "--diagram" in sys.argv:
        game.open_analytics()
    game.run()
