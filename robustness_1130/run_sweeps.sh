for P in runs/data_only_1104/params_latest.pkl runs/overnight_1027_0311/params_latest.pkl pd; do
  T=$(basename $(dirname $P)); [ "$P" = pd ] && T=pd
  ( python3 sweep.py $P --axis friction --levels 0.2 0.3 0.4 0.5 0.7 1.0 1.5 2.0 --out results/sw_${T}_friction.csv
    python3 sweep.py $P --axis push --levels 0 0.5 1.0 1.5 2.0 2.5 3.0 --out results/sw_${T}_push.csv
    python3 sweep.py $P --axis mass --levels 1.0 1.15 1.3 1.5 1.75 2.0 --out results/sw_${T}_mass.csv ) > results/log_${T}_a.txt 2>&1 &
  ( python3 sweep.py $P --axis motors --levels 0.3 0.4 0.5 0.6 0.7 0.8 1.0 1.25 --out results/sw_${T}_motors.csv
    python3 sweep.py $P --axis delay --levels 0 1 2 3 4 --out results/sw_${T}_delay.csv
    python3 sweep.py $P --axis obsnoise --levels 0 0.02 0.05 0.1 0.2 --out results/sw_${T}_obsnoise.csv ) > results/log_${T}_b.txt 2>&1
  wait
done
echo ALLDONE > results/done.txt
