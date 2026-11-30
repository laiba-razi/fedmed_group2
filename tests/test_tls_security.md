# Test: mutual TLS on the Flower gRPC channel

Flower's legacy `start_server(certificates=...)` creates server credentials with
`require_client_auth=False`, which is **one-way TLS**: clients check the server, but
any client that trusts the CA can join. FedMed turns this into **mutual TLS**
(`backend/federated/mtls.py`): the server requires every hospital to present a
certificate signed by the FedMed CA, and each hospital attaches its own key + cert.

## Automated tests

```bash
python -m pytest test_federated.py -k MutualTLS -v
```

| Test | Client presents | Expected | gRPC handshake error on the server |
|---|---|---|---|
| `test_hospital_with_ca_signed_cert_connects` | hospital cert signed by FedMed CA | connects | none |
| `test_client_without_certificate_is_refused` | no certificate | refused | `PEER_DID_NOT_RETURN_A_CERTIFICATE` |
| `test_client_with_foreign_ca_certificate_is_refused` | self-signed cert from another CA | refused | `CERTIFICATE_VERIFY_FAILED` |
| `test_plaintext_client_is_refused` | no TLS at all | refused | `WRONG_VERSION_NUMBER` |

## Manual demo

```bash
backend/privacy/generate_certs.sh 3          # CA + server cert + hospital1..3 client certs
python -m backend.federated.server           # terminal 1 (logs "mTLS enabled")
python rogue_client.py                       # terminal 2: trusts the CA but has no client cert
```

The rogue client is refused during the TLS handshake and never reaches the
federated round. Real hospitals connect with `python -m backend.federated.client --client-id 0`.

Keys live in `backend/privacy/.certs/`, which is git-ignored. The CA key should be kept offline in a real deployment.
