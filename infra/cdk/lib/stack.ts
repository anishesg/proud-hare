import {
  Stack, StackProps, Duration, RemovalPolicy, CfnOutput, SecretValue,
} from "aws-cdk-lib";
import * as ec2 from "aws-cdk-lib/aws-ec2";
import * as ecs from "aws-cdk-lib/aws-ecs";
import * as ecrAssets from "aws-cdk-lib/aws-ecr-assets";
import * as iam from "aws-cdk-lib/aws-iam";
import * as lambda from "aws-cdk-lib/aws-lambda";
import * as lambdaEventSources from "aws-cdk-lib/aws-lambda-event-sources";
import * as logs from "aws-cdk-lib/aws-logs";
import * as dynamodb from "aws-cdk-lib/aws-dynamodb";
import * as sqs from "aws-cdk-lib/aws-sqs";
import * as s3 from "aws-cdk-lib/aws-s3";
import * as sns from "aws-cdk-lib/aws-sns";
import * as secrets from "aws-cdk-lib/aws-secretsmanager";
import * as sfn from "aws-cdk-lib/aws-stepfunctions";
import * as sfnTasks from "aws-cdk-lib/aws-stepfunctions-tasks";
import * as events from "aws-cdk-lib/aws-events";
import * as targets from "aws-cdk-lib/aws-events-targets";
import * as budgets from "aws-cdk-lib/aws-budgets";
import * as apigateway from "aws-cdk-lib/aws-apigateway";
import { Tags } from "aws-cdk-lib";
import { Construct } from "constructs";
import * as path from "path";
import { KillSwitch } from "./killswitch";

const REPO_ROOT = path.resolve(__dirname, "../../..");

export class ProudHareStack extends Stack {
  constructor(scope: Construct, id: string, props?: StackProps) {
    super(scope, id, props);

    // --- VPC ---
    const vpc = new ec2.Vpc(this, "Vpc", {
      maxAzs: 2,
      natGateways: 1,
      subnetConfiguration: [
        { name: "public", subnetType: ec2.SubnetType.PUBLIC, cidrMask: 24 },
        { name: "private", subnetType: ec2.SubnetType.PRIVATE_WITH_EGRESS, cidrMask: 22 },
      ],
    });

    // --- State stores ---
    const stateTable = new dynamodb.Table(this, "StateTable", {
      partitionKey: { name: "pk", type: dynamodb.AttributeType.STRING },
      sortKey: { name: "sk", type: dynamodb.AttributeType.STRING },
      billingMode: dynamodb.BillingMode.PAY_PER_REQUEST,
      removalPolicy: RemovalPolicy.RETAIN,
      pointInTimeRecovery: true,
      timeToLiveAttribute: "ttl",
    });

    stateTable.addGlobalSecondaryIndex({
      indexName: "pr-state-gsi",
      partitionKey: { name: "gsi1pk", type: dynamodb.AttributeType.STRING },
      sortKey: { name: "gsi1sk", type: dynamodb.AttributeType.STRING },
      projectionType: dynamodb.ProjectionType.ALL,
    });

    const artifactBucket = new s3.Bucket(this, "Artifacts", {
      encryption: s3.BucketEncryption.S3_MANAGED,
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      lifecycleRules: [{ expiration: Duration.days(30) }],
      removalPolicy: RemovalPolicy.RETAIN,
    });

    const candidateQueue = new sqs.Queue(this, "CandidateQueue", {
      visibilityTimeout: Duration.hours(1),
      retentionPeriod: Duration.days(4),
    });

    // FIFO queue for PR-lifecycle events. MessageGroupId = PR URL so
    // events for the same PR serialize (no git races); different PRs run
    // in parallel. DelaySeconds=300 on each enqueue debounces bursts of
    // reviewer activity. Content-based deduplication coalesces identical
    // events landing in the same 5-min window into one.
    const followupDlq = new sqs.Queue(this, "FollowupDlq", {
      fifo: true,
      retentionPeriod: Duration.days(14),
      contentBasedDeduplication: true,
    });
    const followupQueue = new sqs.Queue(this, "FollowupQueue", {
      fifo: true,
      visibilityTimeout: Duration.minutes(15),
      retentionPeriod: Duration.days(14),
      contentBasedDeduplication: true,
      deliveryDelay: Duration.minutes(5),
      deadLetterQueue: {
        queue: followupDlq,
        maxReceiveCount: 3,
      },
    });

    const alertTopic = new sns.Topic(this, "AlertTopic", {
      displayName: "proud-hare alerts",
    });

    // --- Secrets ---
    const githubSecret = new secrets.Secret(this, "GithubAppSecret", {
      description: "GitHub App credentials + committer identity for proud-hare",
      secretObjectValue: {
        app_id:          SecretValue.unsafePlainText("FILL_ME_IN"),
        installation_id: SecretValue.unsafePlainText("FILL_ME_IN"),
        private_key:     SecretValue.unsafePlainText("FILL_ME_IN"),
        github_token:    SecretValue.unsafePlainText("FILL_ME_IN"),
        fork_owner:      SecretValue.unsafePlainText("FILL_ME_IN"),
        author_name:     SecretValue.unsafePlainText("FILL_ME_IN"),
        author_email:    SecretValue.unsafePlainText("FILL_ME_IN"),
      },
    });

    // --- Lambda code bundle ---
    const lambdaCode = lambda.Code.fromAsset(path.join(REPO_ROOT, "infra", "lambda.zip"));

    const defaultLambdaEnv = {
      STATE_TABLE:       stateTable.tableName,
      ARTIFACT_BUCKET:   artifactBucket.bucketName,
      GITHUB_SECRET_ARN: githubSecret.secretArn,
    };

    const bedrockPolicy = new iam.PolicyStatement({
      actions: [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
        "bedrock:Converse",
      ],
      resources: ["*"],
    });

    // Helper to grant standard Lambda permissions
    const grantLambdaPerms = (fn: lambda.Function, opts?: { bedrock?: boolean; s3Write?: boolean }) => {
      stateTable.grantReadWriteData(fn);
      githubSecret.grantRead(fn);
      if (opts?.s3Write) artifactBucket.grantReadWrite(fn);
      else artifactBucket.grantRead(fn);
      if (opts?.bedrock) fn.addToRolePolicy(bedrockPolicy);
    };

    // --- Discovery Lambda (daily, finds new repos from target orgs) ---
    const discoverFn = new lambda.Function(this, "DiscoverFn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "bot.discover.handler",
      code: lambdaCode,
      timeout: Duration.minutes(10),
      memorySize: 512,
      logRetention: logs.RetentionDays.ONE_MONTH,
      environment: defaultLambdaEnv,
    });
    grantLambdaPerms(discoverFn, { bedrock: true });

    // --- ListRepos Lambda (~2s, lists eligible repos) ---
    const listReposFn = new lambda.Function(this, "ListReposFn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "bot.orchestrator.list_repos_handler",
      code: lambdaCode,
      timeout: Duration.seconds(30),
      memorySize: 256,
      logRetention: logs.RetentionDays.ONE_MONTH,
      environment: defaultLambdaEnv,
    });
    grantLambdaPerms(listReposFn);

    // --- ScanRepo Lambda (~60-90s, scans ONE repo) ---
    const scanRepoFn = new lambda.Function(this, "ScanRepoFn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "bot.orchestrator.scan_repo_handler",
      code: lambdaCode,
      timeout: Duration.minutes(3),
      memorySize: 512,
      logRetention: logs.RetentionDays.ONE_MONTH,
      environment: defaultLambdaEnv,
    });
    grantLambdaPerms(scanRepoFn, { bedrock: true });

    // --- Collect Lambda (parallel research calls, up to ~90s with 8 threads) ---
    const collectFn = new lambda.Function(this, "CollectFn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "bot.orchestrator.collect_handler",
      code: lambdaCode,
      timeout: Duration.minutes(15),
      memorySize: 512,
      logRetention: logs.RetentionDays.ONE_MONTH,
      environment: defaultLambdaEnv,
    });
    grantLambdaPerms(collectFn, { bedrock: true, s3Write: true });

    // --- Submitter Lambda ---
    const submitterFn = new lambda.Function(this, "SubmitterFn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "bot.submitter.handler",
      code: lambdaCode,
      timeout: Duration.minutes(15),
      memorySize: 512,
      logRetention: logs.RetentionDays.ONE_MONTH,
      environment: defaultLambdaEnv,
    });
    grantLambdaPerms(submitterFn, { bedrock: true });

    // --- Monitor Lambda (PR lifecycle tracking) ---
    const monitorFn = new lambda.Function(this, "MonitorFn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "bot.monitor.handler",
      code: lambdaCode,
      timeout: Duration.minutes(5),
      memorySize: 512,
      logRetention: logs.RetentionDays.ONE_MONTH,
      environment: defaultLambdaEnv,
    });
    grantLambdaPerms(monitorFn, { bedrock: true, s3Write: true });

    // --- Followup Lambda (SQS consumer — processes debounced PR events) ---
    const followupFn = new lambda.Function(this, "FollowupFn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "bot.followup.followup_handler",
      code: lambdaCode,
      timeout: Duration.minutes(5),
      memorySize: 512,
      // SQS batch size 1 + FIFO MessageGroupId ensures per-PR serialization.
      // Different PRs still process in parallel (different groups).
      environment: {
        ...defaultLambdaEnv,
        FOLLOWUP_QUEUE_URL: followupQueue.queueUrl,
      },
    });
    grantLambdaPerms(followupFn, { bedrock: true, s3Write: true });
    followupQueue.grantConsumeMessages(followupFn);
    followupFn.addEventSource(new lambdaEventSources.SqsEventSource(followupQueue, {
      batchSize: 1,
    }));

    // --- Webhook Lambda (real-time GitHub events — enqueues to FIFO) ---
    const webhookFn = new lambda.Function(this, "WebhookFn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "bot.webhook.handler",
      code: lambdaCode,
      timeout: Duration.seconds(30),
      memorySize: 512,
      logRetention: logs.RetentionDays.ONE_MONTH,
      environment: {
        ...defaultLambdaEnv,
        FOLLOWUP_QUEUE_URL: followupQueue.queueUrl,
      },
    });
    grantLambdaPerms(webhookFn, { bedrock: true, s3Write: true });
    followupQueue.grantSendMessages(webhookFn);
    followupQueue.grantSendMessages(monitorFn);
    monitorFn.addEnvironment("FOLLOWUP_QUEUE_URL", followupQueue.queueUrl);

    const webhookApi = new apigateway.LambdaRestApi(this, "WebhookApi", {
      handler: webhookFn,
      proxy: true,
      description: "GitHub webhook receiver for proud-hare",
    });

    // --- ECS cluster + Fargate task ---
    const cluster = new ecs.Cluster(this, "Cluster", { vpc });

    const agentImage = new ecrAssets.DockerImageAsset(this, "AgentImage", {
      directory: REPO_ROOT,
      file: "infra/Dockerfile",
      platform: ecrAssets.Platform.LINUX_AMD64,
      buildArgs: { CACHE_BUST: "v14-exclude-claude-dir" },
      exclude: [
        ".git",
        ".venv",
        "infra/cdk/cdk.out",
        "infra/cdk/node_modules",
        "infra/lambda.zip",
        "**/__pycache__",
        "**/*.pyc",
        "tests",
        "eval",
      ],
    });

    const taskRole = new iam.Role(this, "AgentTaskRole", {
      assumedBy: new iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
    });
    taskRole.addToPolicy(new iam.PolicyStatement({
      actions: [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
        "bedrock:Converse",
        "bedrock:ConverseStream",
      ],
      resources: ["*"],
    }));
    artifactBucket.grantReadWrite(taskRole);
    stateTable.grantReadWriteData(taskRole);
    githubSecret.grantRead(taskRole);

    const taskDef = new ecs.FargateTaskDefinition(this, "AgentTask", {
      cpu: 1024,
      memoryLimitMiB: 2048,
      ephemeralStorageGiB: 30,
      taskRole,
    });
    taskDef.addContainer("agent", {
      image: ecs.ContainerImage.fromDockerImageAsset(agentImage),
      logging: ecs.LogDriver.awsLogs({ streamPrefix: "proud-hare" }),
      environment: {
        AWS_REGION:            this.region,
        ANTHROPIC_MODEL:       "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        CLAUDE_CODE_USE_BEDROCK: "1",
        STATE_TABLE:           stateTable.tableName,
        ARTIFACT_BUCKET:       artifactBucket.bucketName,
        GITHUB_SECRET_ARN:     githubSecret.secretArn,
      },
    });

    // --- Followup Fargate task (lighter: 1 vCPU, 2GB, lower budget) ------
    const followupTaskDef = new ecs.FargateTaskDefinition(this, "FollowupTask", {
      cpu: 1024,
      memoryLimitMiB: 2048,
      ephemeralStorageGiB: 21,
      taskRole,
    });
    followupTaskDef.addContainer("followup-agent", {
      image: ecs.ContainerImage.fromDockerImageAsset(agentImage),
      logging: ecs.LogDriver.awsLogs({ streamPrefix: "proud-hare-followup" }),
      // Dockerfile pins ENTRYPOINT to /app/entrypoint.sh (fix-agent). We must
      // override both entryPoint and command here — setting `command` alone
      // just appends args to the fix-agent entrypoint, which ignores them,
      // so the followup script never executes.
      entryPoint: ["/app/followup_entrypoint.sh"],
      command: [],
      environment: {
        AWS_REGION:              this.region,
        ANTHROPIC_MODEL:         "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        CLAUDE_CODE_USE_BEDROCK: "1",
        STATE_TABLE:             stateTable.tableName,
        ARTIFACT_BUCKET:         artifactBucket.bucketName,
        GITHUB_SECRET_ARN:       githubSecret.secretArn,
        MAX_BUDGET_USD:          "1.00",
      },
    });

    // --- Wire FollowupFn to launch FollowupTask Fargate on demand ---
    const followupSg = new ec2.SecurityGroup(this, "FollowupTaskSG", {
      vpc,
      allowAllOutbound: true,
      description: "SG for FollowupTask Fargate - egress only",
    });
    followupFn.addEnvironment("FOLLOWUP_TASK_ARN", followupTaskDef.taskDefinitionArn);
    followupFn.addEnvironment("ECS_CLUSTER_ARN", cluster.clusterArn);
    followupFn.addEnvironment(
      "ECS_SUBNET_IDS",
      vpc.privateSubnets.map((s) => s.subnetId).join(","),
    );
    followupFn.addEnvironment("ECS_SECURITY_GROUP", followupSg.securityGroupId);
    followupFn.addToRolePolicy(new iam.PolicyStatement({
      actions: ["ecs:RunTask", "ecs:DescribeTasks"],
      resources: [followupTaskDef.taskDefinitionArn, `${followupTaskDef.taskDefinitionArn}:*`],
    }));
    followupFn.addToRolePolicy(new iam.PolicyStatement({
      actions: ["iam:PassRole"],
      resources: [taskRole.roleArn, followupTaskDef.executionRole?.roleArn || "*"],
    }));

    // =====================================================================
    // Step Functions workflow: ListRepos → Map(ScanRepo) → Collect → Map(Fargate+Submit)
    // =====================================================================

    // Phase 1: List eligible repos
    const listRepos = new sfnTasks.LambdaInvoke(this, "ListRepos", {
      lambdaFunction: listReposFn,
      payloadResponseOnly: true,
      retryOnServiceExceptions: true,
    });

    // Phase 2: Fan out — scan each repo in parallel (each gets own Lambda)
    const scanOneRepo = new sfnTasks.LambdaInvoke(this, "ScanOneRepo", {
      lambdaFunction: scanRepoFn,
      payloadResponseOnly: true,
      retryOnServiceExceptions: false,
    });
    scanOneRepo.addCatch(new sfn.Pass(this, "SkipFailedScan", {
      result: sfn.Result.fromObject({ candidate: null }),
    }), { errors: ["States.ALL"], resultPath: "$" });

    const repoScanFanOut = new sfn.Map(this, "RepoScanFanOut", {
      itemsPath: sfn.JsonPath.stringAt("$.repos"),
      resultPath: "$.scan_results",
      maxConcurrency: 15,
    });
    repoScanFanOut.itemProcessor(scanOneRepo);

    // Phase 3: Collect results, rank, fetch guidelines, upload candidates
    const collectResults = new sfnTasks.LambdaInvoke(this, "CollectResults", {
      lambdaFunction: collectFn,
      payloadResponseOnly: true,
      retryOnServiceExceptions: true,
    });

    // Phase 4: Fan out — run Fargate agent + submit for each candidate
    const runAgent = new sfnTasks.EcsRunTask(this, "RunAgent", {
      cluster,
      launchTarget: new sfnTasks.EcsFargateLaunchTarget(),
      taskDefinition: taskDef,
      assignPublicIp: false,
      subnets: { subnetType: ec2.SubnetType.PRIVATE_WITH_EGRESS },
      integrationPattern: sfn.IntegrationPattern.RUN_JOB,
      containerOverrides: [{
        containerDefinition: taskDef.defaultContainer!,
        environment: [
          { name: "REPO_SLUG",         value: sfn.JsonPath.stringAt("$.repo") },
          { name: "ISSUE_NUMBER",      value: sfn.JsonPath.stringAt("$.issue_number") },
          { name: "CANDIDATE_S3",      value: sfn.JsonPath.stringAt("$.candidate_s3") },
          { name: "RESULT_S3_PREFIX",  value: sfn.JsonPath.stringAt("$.result_s3_prefix") },
          { name: "MAX_TURNS",         value: sfn.JsonPath.stringAt("$.max_turns") },
          { name: "MAX_WALL_SECONDS",  value: sfn.JsonPath.stringAt("$.max_wall_seconds") },
          { name: "MAX_BUDGET_USD",    value: sfn.JsonPath.stringAt("$.max_budget_usd") },
        ],
      }],
      resultPath: sfn.JsonPath.DISCARD,
    });
    runAgent.addRetry({
      maxAttempts: 1,
      errors: ["States.TaskFailed"],
      interval: Duration.seconds(30),
    });
    runAgent.addCatch(new sfn.Pass(this, "SkipFailedAgent"), {
      errors: ["States.ALL"],
      resultPath: sfn.JsonPath.DISCARD,
    });

    const waitBeforeSubmit = new sfn.Wait(this, "WaitBeforeSubmit", {
      time: sfn.WaitTime.secondsPath("$.submit_delay_seconds"),
    });

    const submitPR = new sfnTasks.LambdaInvoke(this, "SubmitPR", {
      lambdaFunction: submitterFn,
      payloadResponseOnly: true,
      retryOnServiceExceptions: false,
    });

    const agentChain = sfn.Chain.start(runAgent)
      .next(waitBeforeSubmit)
      .next(submitPR);

    const agentFanOut = new sfn.Map(this, "AgentFanOut", {
      itemsPath: sfn.JsonPath.stringAt("$.candidates"),
      maxConcurrency: 3,
    });
    agentFanOut.itemProcessor(agentChain);

    // Wire the full pipeline
    const workflowLogs = new logs.LogGroup(this, "WorkflowLogs", {
      retention: logs.RetentionDays.ONE_MONTH,
      removalPolicy: RemovalPolicy.DESTROY,
    });

    const workflow = new sfn.StateMachine(this, "Workflow", {
      definitionBody: sfn.DefinitionBody.fromChainable(
        sfn.Chain
          .start(listRepos)
          .next(repoScanFanOut)
          .next(collectResults)
          .next(agentFanOut)
      ),
      stateMachineType: sfn.StateMachineType.STANDARD,
      timeout: Duration.hours(6),
      logs: {
        destination: workflowLogs,
        level: sfn.LogLevel.ERROR,
      },
    });

    // --- Deep contributor Lambda + workflow ---
    const deepContribFn = new lambda.Function(this, "DeepContribFn", {
      runtime: lambda.Runtime.PYTHON_3_12,
      handler: "bot.deep_contributor.handler",
      code: lambdaCode,
      timeout: Duration.minutes(15),
      memorySize: 512,
      logRetention: logs.RetentionDays.ONE_MONTH,
      environment: {
        ...defaultLambdaEnv,
        AGENT_TASK_ARN:    taskDef.taskDefinitionArn,
        ECS_CLUSTER_ARN:   cluster.clusterArn,
        ECS_SUBNET_IDS:    vpc.privateSubnets.map((s) => s.subnetId).join(","),
        ECS_SECURITY_GROUP: followupSg.securityGroupId,
      },
    });
    grantLambdaPerms(deepContribFn, { bedrock: true, s3Write: true });

    // Deep contributor workflow: DeepContribFn → Map(Fargate agent + Submit)
    const deepScan = new sfnTasks.LambdaInvoke(this, "DeepScan", {
      lambdaFunction: deepContribFn,
      payloadResponseOnly: true,
      retryOnServiceExceptions: true,
    });

    const deepRunAgent = new sfnTasks.EcsRunTask(this, "DeepRunAgent", {
      cluster,
      launchTarget: new sfnTasks.EcsFargateLaunchTarget(),
      taskDefinition: taskDef,
      assignPublicIp: false,
      subnets: { subnetType: ec2.SubnetType.PRIVATE_WITH_EGRESS },
      integrationPattern: sfn.IntegrationPattern.RUN_JOB,
      containerOverrides: [{
        containerDefinition: taskDef.defaultContainer!,
        environment: [
          { name: "REPO_SLUG",         value: sfn.JsonPath.stringAt("$.repo") },
          { name: "ISSUE_NUMBER",      value: sfn.JsonPath.stringAt("$.issue_number") },
          { name: "CANDIDATE_S3",      value: sfn.JsonPath.stringAt("$.candidate_s3") },
          { name: "RESULT_S3_PREFIX",  value: sfn.JsonPath.stringAt("$.result_s3_prefix") },
          { name: "MAX_TURNS",         value: sfn.JsonPath.stringAt("$.max_turns") },
          { name: "MAX_WALL_SECONDS",  value: sfn.JsonPath.stringAt("$.max_wall_seconds") },
          { name: "MAX_BUDGET_USD",    value: sfn.JsonPath.stringAt("$.max_budget_usd") },
          { name: "ANTHROPIC_MODEL",   value: sfn.JsonPath.stringAt("$.model") },
        ],
      }],
      resultPath: sfn.JsonPath.DISCARD,
    });
    deepRunAgent.addRetry({
      maxAttempts: 1,
      errors: ["States.TaskFailed"],
      interval: Duration.seconds(30),
    });
    deepRunAgent.addCatch(new sfn.Pass(this, "SkipFailedDeepAgent"), {
      errors: ["States.ALL"],
      resultPath: sfn.JsonPath.DISCARD,
    });

    const deepWait = new sfn.Wait(this, "DeepWaitBeforeSubmit", {
      time: sfn.WaitTime.secondsPath("$.submit_delay_seconds"),
    });
    const deepSubmit = new sfnTasks.LambdaInvoke(this, "DeepSubmitPR", {
      lambdaFunction: submitterFn,
      payloadResponseOnly: true,
      retryOnServiceExceptions: false,
    });

    const deepAgentChain = sfn.Chain.start(deepRunAgent)
      .next(deepWait)
      .next(deepSubmit);

    const deepAgentFanOut = new sfn.Map(this, "DeepAgentFanOut", {
      itemsPath: sfn.JsonPath.stringAt("$.candidates"),
      maxConcurrency: 3,
    });
    deepAgentFanOut.itemProcessor(deepAgentChain);

    const deepWorkflow = new sfn.StateMachine(this, "DeepWorkflow", {
      definitionBody: sfn.DefinitionBody.fromChainable(
        sfn.Chain.start(deepScan).next(deepAgentFanOut)
      ),
      stateMachineType: sfn.StateMachineType.STANDARD,
      timeout: Duration.hours(4),
      logs: {
        destination: workflowLogs,
        level: sfn.LogLevel.ERROR,
      },
    });

    // --- EventBridge schedules ---
    new events.Rule(this, "ScanSchedule", {
      schedule: events.Schedule.rate(Duration.hours(4)),
      targets: [new targets.SfnStateMachine(workflow, {
        input: events.RuleTargetInput.fromObject({ mode: "rotating-scan" }),
      })],
    });

    // MonitorFn runs hourly and enqueues synthetic events onto followupQueue
    // for any open PR with fresh activity — serves as a backfill in case a
    // webhook was missed (GitHub drops webhooks under rate limit / outages).
    // FollowupFn is NOT invoked directly by schedule anymore; it's purely an
    // SQS consumer now (event-source-mapped above).
    new events.Rule(this, "MonitorSchedule", {
      schedule: events.Schedule.rate(Duration.hours(2)),
      targets: [new targets.LambdaFunction(monitorFn)],
    });

    new events.Rule(this, "DiscoverSchedule", {
      schedule: events.Schedule.rate(Duration.hours(12)),
      targets: [new targets.LambdaFunction(discoverFn)],
    });

    new events.Rule(this, "DeepContribSchedule", {
      schedule: events.Schedule.rate(Duration.hours(12)),
      targets: [new targets.SfnStateMachine(deepWorkflow, {
        input: events.RuleTargetInput.fromObject({ mode: "deep-contributor" }),
      })],
    });

    // --- Kill switch + budget ---
    new KillSwitch(this, "KillSwitch", { stateTable, alertTopic });

    alertTopic.addToResourcePolicy(new iam.PolicyStatement({
      principals: [new iam.ServicePrincipal("budgets.amazonaws.com")],
      actions: ["sns:Publish"],
      resources: [alertTopic.topicArn],
    }));

    new budgets.CfnBudget(this, "MonthlyBudget", {
      budget: {
        budgetName: `${id}-monthly`,
        budgetType: "COST",
        timeUnit: "MONTHLY",
        budgetLimit: { amount: 150, unit: "USD" },
        costFilters: { TagKeyValue: ["user:Application$proud-hare"] },
      },
      notificationsWithSubscribers: [
        {
          notification: {
            notificationType: "ACTUAL",
            comparisonOperator: "GREATER_THAN",
            threshold: 50,
            thresholdType: "PERCENTAGE",
          },
          subscribers: [{ subscriptionType: "SNS", address: alertTopic.topicArn }],
        },
        {
          notification: {
            notificationType: "FORECASTED",
            comparisonOperator: "GREATER_THAN",
            threshold: 90,
            thresholdType: "PERCENTAGE",
          },
          subscribers: [{ subscriptionType: "SNS", address: alertTopic.topicArn }],
        },
        {
          notification: {
            notificationType: "ACTUAL",
            comparisonOperator: "GREATER_THAN",
            threshold: 100,
            thresholdType: "PERCENTAGE",
          },
          subscribers: [{ subscriptionType: "SNS", address: alertTopic.topicArn }],
        },
      ],
    });

    Tags.of(this).add("Application", "proud-hare");

    // --- Outputs ---
    new CfnOutput(this, "ArtifactBucketName", { value: artifactBucket.bucketName });
    new CfnOutput(this, "StateTableName",     { value: stateTable.tableName });
    new CfnOutput(this, "CandidateQueueUrl",  { value: candidateQueue.queueUrl });
    new CfnOutput(this, "AlertTopicArn",      { value: alertTopic.topicArn });
    new CfnOutput(this, "GithubSecretArn",    { value: githubSecret.secretArn });
    new CfnOutput(this, "StateMachineArn",    { value: workflow.stateMachineArn });
    new CfnOutput(this, "ListReposFnArn",     { value: listReposFn.functionArn });
    new CfnOutput(this, "ScanRepoFnArn",      { value: scanRepoFn.functionArn });
    new CfnOutput(this, "CollectFnArn",       { value: collectFn.functionArn });
    new CfnOutput(this, "SubmitterFnArn",     { value: submitterFn.functionArn });
    new CfnOutput(this, "MonitorFnArn",       { value: monitorFn.functionArn });
    new CfnOutput(this, "FollowupFnArn",     { value: followupFn.functionArn });
    new CfnOutput(this, "DiscoverFnArn",     { value: discoverFn.functionArn });
    new CfnOutput(this, "WebhookFnArn",       { value: webhookFn.functionArn });
    new CfnOutput(this, "WebhookUrl",          { value: webhookApi.url });
    new CfnOutput(this, "DeepContribFnArn",  { value: deepContribFn.functionArn });
    new CfnOutput(this, "DeepWorkflowArn",   { value: deepWorkflow.stateMachineArn });
  }
}
