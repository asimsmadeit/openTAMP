#for N in 1 2 3 4 5
#do
#for S in third
#do

#python3 -W ignore policy_hooks/run_training.py -c policy_hooks.robosuite.jnt_pick_hyp \

python3 -W ignore -m cProfile -o profile_out policy_hooks/run_training.py -c policy_hooks.new_specs.floorplan_domain_belief \
                                                -llus 100  -hlus 100 \
                                                -spl -hln 4 -lln 4 -hldim 128 -lldim 128 \
                                                -lr_schedule adaptive \
                                                -imwidth 256 -imheight 256 \
                                                -lr 0.00005 \
                                                -hllr 0.001 -lldec 0.0001 -hldec 0.0004 \
                                                -motion 4 \
                                                -n_gpu 0 \
                                                -hl_recur \
                                                -rollout 0 \
                                                -task 1 \
                                                -warm 100 \
                                                -opt_ratio 0.9 -dagger_ratio 0.1 \
                                                -ind 0 \
						-descr $1 \
                                                -test $1_0

# sleep 1800 
# pkill -f run_train -9
# pkill -f ros -9
# sleep 5∂


#done
#done

