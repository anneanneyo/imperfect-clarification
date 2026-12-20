from typing import cast

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL

from checkpoint_api.config import Settings
from checkpoint_api.db import Base

database_url = cast(URL | None, context.config.attributes.get("database_url"))
if database_url is None:
    database_url = Settings().sqlalchemy_url()

if context.is_offline_mode():
    context.configure(
        url=database_url.render_as_string(hide_password=False),
        target_metadata=Base.metadata,
        literal_binds=True,
    )
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=Base.metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()
