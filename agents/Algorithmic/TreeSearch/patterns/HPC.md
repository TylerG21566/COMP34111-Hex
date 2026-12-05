# Making MoHex games on the HPC

The bot learns its move ratings from games of MoHex playing itself. Making these games is the slow part, and it runs on one core per game, so an HPC node with many cores makes them much faster. Run the commands from `agents/Algorithmic`.

1. **Get the libraries.** This needs no root.

   ```bash
   conda create -n mohex -c conda-forge cmake boost-cpp libdb
   conda activate mohex
   ```

2. **Build MoHex.** The script downloads Benzene, fixes it for newer Boost, and builds it.

   ```bash
   bash TreeSearch/patterns/build_mohex.sh ~/benzene
   ```

3. **Make games.** Run this as a batch job on a compute node, not the login node, with the conda environment active. Set `--processes` to the number of cores. If the job stops, run the same command again: it carries on from where it stopped.

   ```bash
   python3 TreeSearch/patterns/mohex_games.py ~/benzene/build/src/mohex/mohex games.jsonl \
       --games 5000 --processes 64
   ```

   Run only one job at a time. Separate jobs would play the same random openings.

4. **Send back `games.jsonl`.** To use the games, add them to the existing ones, then retrain and rebuild the bot. The `0` means no new games are made here.

   ```bash
   cat games.jsonl >> TreeSearch/patterns/data/mohex_games.jsonl
   bash train_patterns.sh 0
   ```
