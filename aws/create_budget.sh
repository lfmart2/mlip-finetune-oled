#!/usr/bin/env bash
# Cost guardrail (DECISIONS_LOG row 9): e-mail alerts when AWS usage reaches $50, $100, $150.
#     bash aws/create_budget.sh you@example.com
# IncludeCredit=false makes the budget count usage BEFORE credits are applied; otherwise the
# credits would hide the spending and no alert would ever fire.
set -euo pipefail
EMAIL="${1:?give the e-mail address for alerts}"
aw() { aws --profile mlip --region us-east-2 "$@"; }
ACCT=$(aw sts get-caller-identity --query Account --output text)

notif() {   # one alert: actual spend above $1
    printf '{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":%s,"ThresholdType":"ABSOLUTE_VALUE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"%s"}]}' "$1" "$EMAIL"
}
aw budgets create-budget --account-id "$ACCT" \
    --budget '{"BudgetName":"mlip-credits","BudgetLimit":{"Amount":"150","Unit":"USD"},"TimeUnit":"ANNUALLY","BudgetType":"COST","CostTypes":{"IncludeCredit":false,"IncludeRefund":false}}' \
    --notifications-with-subscribers "[$(notif 50),$(notif 100),$(notif 150)]"
aw budgets describe-budgets --account-id "$ACCT" --query "Budgets[].[BudgetName,BudgetLimit.Amount,TimeUnit]" --output table
