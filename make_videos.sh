#!/bin/bash
# Render every presentation video to videos/ (no screen recording needed).
set -e
mkdir -p videos
python record.py --kind random --out videos/01_random.mp4 --label "Random driver"
python record.py --kind bc --path checkpoints/bc_policy.pt --out videos/02_bc_only.mp4 --label "Behavior cloning only (90% action accuracy)"
python record.py --kind dqn --path checkpoints/dqn_s0/final.pt --out videos/03_double_dqn.mp4 --label "Double DQN (seed 0)"
python record.py --kind ppo --path checkpoints/ppo_s0/final.zip --out videos/04_ppo.mp4 --label "PPO (seed 0)"
python record.py --kind ppo --path checkpoints/bcppo_s0/final.zip --out videos/05_bc_ppo.mp4 --label "BC -> PPO (seed 0)"
python record.py --kind ai --out videos/06_builtin_ai.mp4 --label "Built-in AI (reference)"
python record.py --kind ppo --path checkpoints/ppo_snow_s1/final.zip --track snowtuxpeak --out videos/07_exploit_backwards.mp4 --label "Snowtuxpeak: PPO seed 1 exploits the reward (drives backwards)"
python record.py --kind ppo --path checkpoints/ppo_snow_guard_s0/final.zip --track snowtuxpeak --out videos/08_snow_ppo_guard.mp4 --label "Snowtuxpeak: PPO with progress guard"
python record.py --kind ai --track snowtuxpeak --out videos/09_snow_builtin_ai.mp4 --label "Snowtuxpeak: built-in AI"
python record.py --kind ppo --path checkpoints/ppo_s0/final.zip --track zengarden --out videos/10_unseen_zengarden.mp4 --label "Unseen track (Zen Garden): PPO trained on Lighthouse"
# side-by-side comparisons (left | right)
ffmpeg -y -loglevel error -i videos/04_ppo.mp4 -i videos/06_builtin_ai.mp4 -filter_complex "[0:v][1:v]hstack=inputs=2:shortest=0[v]" -map "[v]" -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p videos/11_ppo_vs_ai.mp4
ffmpeg -y -loglevel error -i videos/07_exploit_backwards.mp4 -i videos/08_snow_ppo_guard.mp4 -filter_complex "[0:v][1:v]hstack=inputs=2:shortest=0[v]" -map "[v]" -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p videos/12_exploit_vs_fixed.mp4
echo VIDEOS DONE