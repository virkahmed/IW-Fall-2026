while [ ! -f results/done.txt ]; do sleep 10; done
full() { P=$1; T=$2
  ( python3 sweep.py $P --tag $T --axis friction --levels 0.2 0.3 0.4 0.5 0.7 1.0 1.5 2.0 --out results/sw_${T}_friction.csv
    python3 sweep.py $P --tag $T --axis push --levels 0 0.5 1.0 1.5 2.0 2.5 3.0 --out results/sw_${T}_push.csv
    python3 sweep.py $P --tag $T --axis mass --levels 1.0 1.15 1.3 1.5 1.75 2.0 --out results/sw_${T}_mass.csv ) > results/log_${T}_a.txt 2>&1 &
  ( python3 sweep.py $P --tag $T --axis motors --levels 0.3 0.4 0.5 0.6 0.7 0.8 1.0 1.25 --out results/sw_${T}_motors.csv
    python3 sweep.py $P --tag $T --axis delay --levels 0 1 2 3 4 --out results/sw_${T}_delay.csv
    python3 sweep.py $P --tag $T --axis obsnoise --levels 0 0.02 0.05 0.1 0.2 --out results/sw_${T}_obsnoise.csv ) > results/log_${T}_b.txt 2>&1
  wait; }
# checkpoints first (compute tradeoff)
for S in 000020971520 000052428800 000104857600 000209715200 000314572800; do
  T=ckpt_$S
  ( python3 sweep.py runs/overnight_1027_0311/params_$S.pkl --tag $T --axis friction --levels 1.0 0.5 --out results/ck_${T}.csv
    python3 sweep.py runs/overnight_1027_0311/params_$S.pkl --tag $T --axis push --levels 1.0 --out results/ck_${T}.csv ) > results/log_$T.txt 2>&1 &
  python3 sweep.py runs/overnight_1027_0311/params_$S.pkl --tag $T --axis motors --levels 0.8 --out results/ck_${T}_m.csv > results/log_${T}_m.txt 2>&1
  python3 sweep.py runs/overnight_1027_0311/params_$S.pkl --tag $T --axis mass --levels 1.15 --out results/ck_${T}_m.csv >> results/log_${T}_m.txt 2>&1
  wait
done
full runs/scratch_1104/params_latest.pkl scratch_1104
full runs/finetune_1104/params_latest.pkl finetune_1104
full runs/long_1109_1821/params_latest.pkl long_1109_1821
echo ALLDONE > results/done2.txt
