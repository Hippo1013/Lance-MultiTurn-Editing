#!/usr/bin/env python3
"""Preserved third-turn EdiVal scoring, batch qualification and paired analysis."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.edival_intervention_effects.cli import main
if __name__ == '__main__': main()
