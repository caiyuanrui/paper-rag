from paper_rag.config import get_config


def test_default_config():
    config = get_config()
    assert len(config.api_key) > 10
    assert config.chat_model == "gpt-4o-mini"
