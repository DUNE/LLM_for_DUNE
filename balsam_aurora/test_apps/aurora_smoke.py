from balsam.api import ApplicationDefinition

class AuroraSmokeTest(ApplicationDefinition):
    site = "AskDUNE_Aurora"

    command_template = (
        "cd /flare/LLM_for_DUNE/users/aleena/askdune/LLM_for_DUNE/askdune_app && "
        "/flare/LLM_for_DUNE/users/aleena/askdune/askdune_indexing_venv/bin/python "
        "-c 'import os, sys, socket, torch, chromadb, sentence_transformers; "
        "print(\"HOSTNAME:\", socket.gethostname()); "
        "print(\"PYTHON:\", sys.executable); "
        "print(\"FLARE_ACCESS:\", os.path.isdir(\"/flare\")); "
        "print(\"TORCH:\", torch.__version__); "
        "print(\"CHROMADB:\", chromadb.__version__); "
        "print(\"SENTENCE_TRANSFORMERS:\", sentence_transformers.__version__); "
        "print(\"XPU_AVAILABLE:\", torch.xpu.is_available()); "
        "print(\"XPU_COUNT:\", torch.xpu.device_count()); "
        "print(\"ASKDUNE_ENV_TEST_OK\")'"
    )
