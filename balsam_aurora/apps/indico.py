from balsam.api import ApplicationDefinition

class AskDUNEIndico(ApplicationDefinition):
    site = "AskDUNE_Aurora"
    command_template = (
        "bash -lc '"
        "cd /flare/LLM_for_DUNE/users/aleena/askdune/LLM_for_DUNE/askdune_app && "
        "export PYTHONPATH=/flare/LLM_for_DUNE/users/aleena/askdune/LLM_for_DUNE/askdune_app:${PYTHONPATH:-} && "
        "/flare/LLM_for_DUNE/users/aleena/askdune/askdune_indexing_venv/bin/python "
        "scripts/run_indico_indexing_parallel.py "
        "--start {{ start }} "
        "--limit {{ limit }} "
        "--workers {{ workers }} "
        "--batch-size {{ batch_size }} "
        "--max-pending {{ max_pending }} "
        "--index-path {{ index_path }}"
        "'"
    )
