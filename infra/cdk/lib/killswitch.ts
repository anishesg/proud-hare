import { Duration } from "aws-cdk-lib";
import * as iam from "aws-cdk-lib/aws-iam";
import * as lambda from "aws-cdk-lib/aws-lambda";
import * as dynamodb from "aws-cdk-lib/aws-dynamodb";
import * as sns from "aws-cdk-lib/aws-sns";
import * as snsSubs from "aws-cdk-lib/aws-sns-subscriptions";
import * as logs from "aws-cdk-lib/aws-logs";
import { Construct } from "constructs";

export interface KillSwitchProps {
  stateTable: dynamodb.ITable;
  alertTopic: sns.ITopic;
}

/** Subscribes a small Lambda to the budget SNS topic; when the budget alert
 *  fires, the Lambda flips bot_enabled=false in DynamoDB which every agent
 *  session checks at the top of its run.  Hard stop, no human in the loop. */
export class KillSwitch extends Construct {
  constructor(scope: Construct, id: string, props: KillSwitchProps) {
    super(scope, id);

    const fn = new lambda.Function(this, "Fn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "index.handler",
      timeout: Duration.seconds(15),
      logRetention: logs.RetentionDays.ONE_MONTH,
      code: lambda.Code.fromInline(`
import json, os, boto3
TABLE = os.environ["STATE_TABLE"]
ddb = boto3.resource("dynamodb").Table(TABLE)
def handler(event, _ctx):
    # Triggered by the budget SNS topic when actual or forecast spend
    # crosses threshold. Any invocation sets the kill switch.
    ddb.put_item(Item={
        "pk": "CONTROL", "sk": "bot_enabled",
        "value": False,
        "reason": "budget threshold tripped",
        "source": json.dumps(event)[:4000],
    })
    return {"ok": True}
`),
      environment: { STATE_TABLE: props.stateTable.tableName },
    });
    props.stateTable.grantReadWriteData(fn);

    // Any publish to the alert topic trips the switch. The budget itself is
    // the only publisher (we wire it separately in the stack).
    props.alertTopic.addSubscription(new snsSubs.LambdaSubscription(fn));

    // The Lambda also needs sns:Publish back to itself would be silly; it
    // only needs DDB write which we've already granted.
  }
}
