# Transactional outbox

A service that must update its own tables and notify another system can write both the business row and an outbox row in one local transaction. A publisher process then reads unpublished outbox rows and hands them to the broker. If the process stops after the database commit, the row is still there and the send is retried. The broker does not have to enlist in the database transaction.
