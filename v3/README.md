# llm.c, third version

**Experiment only. Do not use in production.**

This separate C11 implementation targets [Alexey Fateev’s original llm.asm trilogy](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e). The earlier [small and optimized builds](../README.md) are unchanged. All three new programs use C source. Python scripts are for model preparation and testing.

From the repository root, [prepare the model](../README.md#try-it-in-a-terminal) once. The trainer uses its own text data and can run without Qwen.

```sh
make -C v3 inference train
build/v3/llm -m model.asmbin -t 4 -p 'What is 2+2?' -n 8
build/v3/llm -m model.asmbin -t 4 --chat
make -C v3 check
```

Use `make -C v3 os` with Clang and lld-link for the [bootable chat environment](BOOT.md). This version uses UEFI services for startup, input, output and multiprocessing. For numerical checks and checkpoint tests, run `make -C v3 check-train`. All executables and images live in `build/v3`.

The reference algorithms and file layouts come from [llm.asm](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e), under the [MIT license](../LICENSE). Weights are distributed separately by Qwen.
