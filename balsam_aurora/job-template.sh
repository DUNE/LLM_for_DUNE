#!/bin/bash
#PBS -l select={{ num_nodes }}:system=aurora,place=scatter
#PBS -l walltime={{ wall_time_min // 60 }}:{{ wall_time_min % 60 }}:00
#PBS -l filesystems=home:flare
#PBS -A {{ project }}
#PBS -q {{ queue }}

export HTTP_PROXY=http://proxy.alcf.anl.gov:3128
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
export http_proxy=http://proxy.alcf.anl.gov:3128
export https_proxy=http://proxy.alcf.anl.gov:3128

#remove export PMI_NO_FORK=1
# Initialize Aurora framework and Intel GPU libraries
module load frameworks/2026.1.0

export BALSAM_SITE_PATH={{ balsam_site_path }}
cd "$BALSAM_SITE_PATH"

# Make AskDUNE and Balsam application modules importable
export PYTHONPATH="${BALSAM_SITE_PATH}:${PYTHONPATH:-}"
echo "PYTHONPATH=$PYTHONPATH"

echo "Starting balsam launcher at $(date)"

{{ launcher_cmd }} -j {{ job_mode }} -t {{ wall_time_min - 2 }}{% for k, v in filter_tags.items() %} --tag {{ k }}={{ v }}{% endfor %}{% if partitions %} {{ partitions }}{% endif %}

echo "Balsam launcher done at $(date)"
