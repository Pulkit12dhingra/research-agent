import ssl

from agents.async_fetch import fetch_agent


def test_fetch_client_uses_verified_certifi_bundle_and_identifying_user_agent():
    assert fetch_agent._SSL_CONTEXT.verify_mode == ssl.CERT_REQUIRED
    assert fetch_agent._SSL_CONTEXT.check_hostname is True
    assert fetch_agent._SSL_CONTEXT.cert_store_stats()["x509_ca"] > 0
    assert fetch_agent._USER_AGENT.startswith("ResearchAgent/")
    assert "github.com/Pulkit12dhingra/research-agent" in fetch_agent._USER_AGENT
