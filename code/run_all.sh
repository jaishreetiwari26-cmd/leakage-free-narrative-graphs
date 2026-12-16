set -e
cd /home/claude
python3 -I -W ignore src/s1_extract.py 2 > work/s1.log
python3 -I src/run_main.py > work/main.log 2>&1 &
P1=$!
python3 -I src/run_sens.py > work/sens.log 2>&1 &
P2=$!
wait $P1
python3 -I src/run_cross.py > work/cross.log 2>&1
python3 -I src/run_market.py > work/market.log 2>&1
python3 -I src/run_roll.py > work/roll.log 2>&1 &
P3=$!
wait $P2; wait $P3
echo ALLDONE > work/alldone.txt
