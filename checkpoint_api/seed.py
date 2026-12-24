from .config import Settings
from .db import Database
from .service import seed_archive


def main() -> None:
    settings = Settings()
    db = Database(settings.sqlalchemy_url())
    try:
        with db.sessions() as session:
            seed_archive(session, settings.results_dir)
    finally:
        db.engine.dispose()


if __name__ == "__main__":
    main()
