"""The provider's config panel in the Hermes dashboard and Desktop; values land in
$HERMES_HOME/knowledge-fabric/config.json, the key in .env."""

from plugins.memory.config_schema import KIND_SECRET, KIND_TEXT, ProviderConfigSchema, ProviderField

CONFIG_SCHEMA = ProviderConfigSchema(
    name="knowledge-fabric",
    label="Knowledge Fabric",
    fields=(
        ProviderField(
            key="api_key",
            label="API key",
            kind=KIND_SECRET,
            env_key="KNOWLEDGE_FABRIC_API_KEY",
            placeholder="sk_...",
            inline=True,
        ),
        ProviderField(
            key="user_names",
            label="Your names",
            kind=KIND_TEXT,
            placeholder="Asha Rao, Asha",
            description="The names you go by, comma-separated, full name first.",
        ),
        ProviderField(
            key="owner_ids",
            label="Your messaging ids",
            kind=KIND_TEXT,
            placeholder="telegram:123456",
            description="Messaging platforms only. Memory stays off for anyone else and in group chats.",
        ),
        ProviderField(
            key="collection_id",
            label="Memory collection id",
            kind=KIND_TEXT,
            description="Set by setup. Paste an existing id to reuse a memory, e.g. from another machine.",
        ),
        ProviderField(
            key="base_url",
            label="Knowledge Fabric URL",
            kind=KIND_TEXT,
            placeholder="https://api.sarvam.ai/knowledge-fabric",
        ),
    ),
)
