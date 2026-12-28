"""Knowledge Fabric memory provider for Hermes Agent: the folder Hermes installs.

``client`` talks to Knowledge Fabric; ``plugin`` is the provider and calls it.
"""

from typing import Any

from .plugin import KnowledgeFabricMemoryProvider


# Hermes finds a memory provider by this call in the folder's __init__.py.
def register(ctx: Any) -> None:
    ctx.register_memory_provider(KnowledgeFabricMemoryProvider())
