#!/bin/bash
#SBATCH --job-name=codex
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=output.log

codex exec "Answer the question in the migrate_prompt.md file from this directory, saving a report where you describe what you did called migrate_report.md in this directory." \
  --cd . \
  --model gpt-6.1-terra \
  --sandbox workspace-write 
