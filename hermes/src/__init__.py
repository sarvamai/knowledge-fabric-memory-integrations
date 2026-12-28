"""Sarvam Knowledge Fabric memory for Hermes Agent: the folder Hermes installs.

``client`` talks to Knowledge Fabric; ``plugin`` is the provider and calls it.
"""

from hermes_sdk import Plugin, SetupContext

from .plugin import KnowledgeFabricMemoryProvider, bind_services

plugin = Plugin()


@plugin.setup
def setup(ctx: SetupContext) -> None:
    bind_services(ctx.services)


plugin.memory(KnowledgeFabricMemoryProvider)
