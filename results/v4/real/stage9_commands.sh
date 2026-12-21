cd /v/Project/Visor
P=".venv/Scripts/python.exe -W ignore scripts/run_real.py --backend mock"
for m in overhead_wrist overhead_only; do
  $P --camera-mode $m --shadow
  $P --camera-mode $m --real --slow --episodes 3
  $P --camera-mode $m --real --episodes 10 --seed 940100
done
$P --camera-mode overhead_wrist --real --episodes 2 --seed 940200 --wrist_fault 8
