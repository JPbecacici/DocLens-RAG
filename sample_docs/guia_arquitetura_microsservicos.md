# Guia de Arquitetura de Microsserviços e Resiliência em Produção

**Identificador Técnico:** `ARCH-SPEC-2026-11`
**Mantenedor:** Engenharia de Plataforma e Confiabilidade (SRE)
**Escopo:** Serviços de núcleo financeiro, pedidos e mensageria orientada a eventos

---

## 1. Visão Geral da Topologia

A plataforma adota uma arquitetura orientada a domínios desacoplados, exposta externamente por um único **API Gateway** gerenciado com terminação TLS 1.3, validação de tokens JWT assinados via JWKS e controle de taxa (*rate limiting*) distribuído por tenant.

Os microsserviços comunicam-se de duas formas bem definidas:
- **Comunicação Síncrona (gRPC / HTTP2):** Restrita a consultas de leitura com baixa latência e validação imediata de saldo ou permissões. Toda chamada síncrona entre serviços deve possuir *timeout* explícito máximo de **800 ms** na camada de cliente.
- **Comunicação Assíncrona (Apache Kafka):** Padrão obrigatório para mutações de estado críticas, como criação de pedidos, liquidação de pagamentos e disparo de notificações, evitando acoplamento temporal entre domínios.

---

## 2. Metas de Disponibilidade (SLA / SLO) e Orçamento de Erros

Todos os serviços classificados como **Tier-1** (Pagamentos, Autenticação e Pedidos) seguem contratos rigorosos de confiabilidade:

- **SLA Alvo Contratual:** **99,95% de disponibilidade mensal**, equivalente a uma janela máxima permitida de indisponibilidade de aproximadamente **21 minutos e 54 segundos por mês**.
- **SLO de Latência (p95):** Respostas de endpoints críticos devem completar em até **250 ms** no percentil 95 e até **600 ms** no percentil 99, medidos na borda do API Gateway.
- **Política de Error Budget:** Caso um serviço consuma mais de 80% do orçamento de erros mensal antes do dia 20 do ciclo, novas entregas de funcionalidades não essenciais são congeladas automaticamente, priorizando exclusivamente correções de estabilidade e dívidas de observabilidade.

---

## 3. Padrões de Resiliência: Circuit Breaker, Retry e Bulkhead

Para evitar falhas em cascata quando uma dependência externa ou serviço downstream degrada, todos os clientes HTTP e gRPC internos utilizam a biblioteca corporativa de resiliência com os seguintes parâmetros padrão:

1. **Circuit Breaker:**
   - **Limiar de Abertura (Threshold):** O circuito abre automaticamente após **5 falhas consecutivas** (erros `5xx` ou timeouts) registradas dentro de uma janela deslizante de **30 segundos**.
   - **Estado Half-Open:** Após permanecer aberto por **15 segundos**, o circuito entra em modo *half-open* e permite até 3 requisições de sondagem. Se todas forem bem-sucedidas, o circuito fecha; caso contrário, retorna ao estado aberto por mais 15 segundos.
2. **Retry com Backoff Exponencial e Jitter:**
   - Permitido **apenas para operações idempotentes** (`GET`, `HEAD` ou mutações protegidas por chave de idempotência).
   - Máximo de **3 tentativas** com backoff inicial de 100 ms, fator multiplicador 2x e *full jitter* aleatório para evitar tempestades de reconexão (*thundering herd*).
3. **Bulkhead (Isolamento de Pools):**
   - Cada integração externa possui seu próprio pool limitado de conexões e semáforo de concorrência, impedindo que a lentidão em um parceiro esgote todas as threads do servidor de aplicação.

---

## 4. Mensageria Idempotente, Outbox e Dead-Letter Queue

Para garantir entrega confiável sem perda nem duplicação de efeitos colaterais no processamento de pedidos:

- **Transactional Outbox Pattern:** O serviço grava a entidade de negócio e o evento correspondente na mesma transação local do PostgreSQL. Um conector CDC (*Change Data Capture*) publica os registros da tabela `outbox_events` para o Kafka em ordem garantida.
- **Idempotência no Consumidor:** Cada evento carrega um cabeçalho obrigatório `X-Idempotency-Key` (UUID v7). Os consumidores mantêm uma tabela de deduplicação com retenção mínima de 7 dias antes de efetivar escritas de negócio.
- **Dead-Letter Queue (DLQ):** Eventos que falharem após 5 tentativas de processamento assíncrono são encaminhados automaticamente para o tópico **`dlq-orders-v2`**, acompanhados de *stack trace*, timestamp UTC e identificador de correlação (`trace_id`), disparando alerta automático de severidade P2 no PagerDuty.

---

## 5. Observabilidade Padronizada

Nenhum serviço entra em produção sem os três pilares instrumentados desde o primeiro deploy:

- **Tracing Distribuído:** Instrumentação obrigatória com **OpenTelemetry** propagando contexto W3C (`traceparent`) entre Gateway, microsserviços e tópicos Kafka.
- **Métricas:** Coleta via **Prometheus** no endpoint `/metrics` seguindo o método RED (*Rate, Errors, Duration*), com painéis padronizados no Grafana e alertas baseados em *burn rate* multi-janela.
- **Logs Estruturados:** Formato JSON obrigatório em `stdout`, contendo `timestamp`, `level`, `service`, `trace_id`, `span_id` e mascaramento automático de dados pessoais sensíveis (PII/LGPD como CPF, e-mail e tokens).

---

## 6. Estratégia de Deploy Progressivo (Canary Release)

As implantações em Kubernetes utilizam Argo Rollouts com promoção progressiva automatizada por métricas do Prometheus:

1. **Etapa 1 — Canário Inicial (5% do tráfego):** Permanece por **10 minutos** validando taxa de erro HTTP 5xx inferior a 0,2% e latência p95 dentro do SLO.
2. **Etapa 2 — Expansão Controlada (25% do tráfego):** Permanece por **15 minutos** sob monitoramento contínuo de saturação de CPU, memória e consumo de conexões de banco.
3. **Etapa 3 — Promoção Total (100% do tráfego):** Concluída automaticamente após aprovação das verificações anteriores. Qualquer violação de métrica dispara **rollback automático** em menos de 30 segundos para a revisão estável anterior.
