# Benchmark teacher generation

Each arm generates every original assistant turn in the same 256 training conversations. The queued comparison selects 256 conversations proportionally across the registered source and prompt-length groups. It selects members through a fixed hash of each conversation ID, preserves original indices, and records single-turn and multi-turn coverage. The low-level command supports explicit panels and contiguous samples. The benchmark verifies the registered corpus and frozen Qwen snapshot before loading the teacher. Each arm writes its SQLite state, ordered export and measurements under `qualification/generation-throughput/TRIAL/ARM/`.

1. In a single-GPU allocation, run the reviewed sequential queue wrapper with the study's vLLM Python.

   ```sh
   "$VLLM_PYTHON" -m training.cluster.run_generation_benchmark --root "$STUDY_ROOT" --name rolling-v1
   ```

   The wrapper retains the worker lease across three fresh processes. Each retry creates a fresh trial for valid timing. The completion record binds the committed source, panel and comparison. The queue requests three hours of remaining allocation time as admission headroom. Actual duration comes from the measurements.

   For manual component runs, keep the GPU, runtime, trial name and panel the same for these three processes. Run the commands sequentially.

   ```sh
   "$VLLM_PYTHON" -m training.benchmark_generation --root "$STUDY_ROOT" --trial trial1 --arm fixed16
   "$VLLM_PYTHON" -m training.benchmark_generation --root "$STUDY_ROOT" --trial trial1 --arm rolling16
   "$VLLM_PYTHON" -m training.benchmark_generation --root "$STUDY_ROOT" --trial trial1 --arm rolling32
   ```

   For a sparse panel, pass the same `--panel PATH` to all three commands. The JSON array must contain 256 pairs of original source indices and conversation IDs in source order. The driver checks each ID against the corresponding original row. For a contiguous panel, `--start-index N` selects the first row.

2. After the three processes finish, compare their exports and measurements.

   ```sh
   "$VLLM_PYTHON" -m training.benchmark_generation --root "$STUDY_ROOT" --trial trial1 --compare
   ```

   Read `comparison.json` in the trial directory. The generation timer covers prompt preparation, teacher generation and turn persistence. The report records engine startup and process work through export separately. The one-second CUDA memory samples include the vLLM worker and other allocations on the visible GPU. Brief peaks can occur between samples.

3. Compare completion tokens per second and completed conversations per second along with the generation wall time.

   Each completed conversation can produce several turns. A change in sampled answers can change their lengths and the prompts for later turns. The comparison counts completion differences at identical prompts, later prompt differences after earlier output changes, unexpected prompt differences, and changes in turn outcomes or metadata. Each arm also checks the per-turn seeds, token masks, length limits and terminal tokens. The ordered file hashes provide the exact export comparison.

4. If the allocation interrupts an arm, repeat the same command to resume its SQLite state.

   The rolling scheduler commits completed turns and discards unfinished requests. A resumed arm reconstructs the next prompt from committed teacher completions. The comparison reports timing ratios for fresh, uninterrupted arms whose structural checks pass. Structural checks cover policy, identity and unexplained prompt changes. Sampled completions may differ across batch schedules, and the comparison reports those differences separately. Use a new trial name for a fresh measurement. To check reproducibility, repeat the three processes in a different order on the same GPU.

The benchmark writes a separate qualification export for every arm. The existing generation audit continues to identify the original production generator by its frozen hash.
