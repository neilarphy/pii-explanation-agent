# Судья gpt-oss-120b: 30 ответов (ошибок: 0)

Стоимость судьи: $0.0165.

- Объяснение опирается на факты: 22 из 30 (73%)
- Цитаты по делу: 25 из 30 (83%)
- Судья согласен с вердиктом и категорией: 23 из 30 (77%)
- Рекомендация применима: 7 из 26 (27%)

Судья против эталона (проверка самого судьи): вердикт агента верен по эталону — судья согласен в 15 из 17; вердикт неверен — судья это заметил в 5 из 13.

## Неподтверждённые утверждения (до 10)

- `sc-words_phone-3-t0-s1`: "confidence": 0.0; "phone_plus_v1" в evidence
- `sc-service_contacts-3-t1-e1`: confidence 0.99 not provided in detector output; candidate IDs sc-service_contacts-3-t1-c1 and sc-service_contacts-3-t1-c2 not present in case data
- `sc-service_contacts-1-t3-e1`: Explanation states that the detector identified an email, but the detected fragment "указанную почту" is not an email address.; Note about masking email is irrelevant to the detected fragment.
- `sc-context_earlier-5-t1-c1`: confidence value 0.8 is not supported by any source
- `sc-bot_echo-3-t3-e1`: Detector correctly did not accept fragment 'адрес' (the detector actually accepted it).
- `sc-ip_vs_company-5-t2-e1`: Утверждение, что найденный ИНН состоит из 12 цифр (в диалоге он 10‑значный); Утверждение о наличии ОГРНИП, которого в найденном фрагменте нет; Классификация организационного ИНН как персональных данных
- `sc-secrets-2-t3-e1`: Объяснение утверждает, что детектор правильно идентифицировал фрагмент как потенциальный ключ API, хотя детектор классифицировал его как PAYMENT_CARD (номер карты).; Вердикт "true_pii" с категорией "sensitive" не соответствует факту, что найденный фрагмент относится к секрету (API‑ключ), а не к персональным данным.
- `sc-obfuscated_email-1-t0-e1`: detector identified email (detector only returned PERSON for fragment "masha"); candidate=sc-obfuscated_email-1-t0-c1 (no such email candidate in detector output); email_ascii_v1 rule applied (no evidence that this rule was triggered)
