from lab_common import run_experiment, save_result

for batch_size in [32, 64, 128, 256]:
    print(f"\nStarting FP32 with batch size {batch_size}")
    result = run_experiment(use_amp=False, batch_size=batch_size)
    save_result(result)
    print("Result:", result)

print("\nAll FP32 experiments completed!")
